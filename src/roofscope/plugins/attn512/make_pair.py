"""Generate fa_pair.py: FA4's SM90 forward kernel turned into a head-dimension-512 kernel that
splits the head dimension across a cluster of two CTAs.

Each CTA of the pair owns one half (256 columns) of Q, K, V and O for the same 128 query rows.
It computes the partial scores S_r = Q_r K_r^T over its half of the head dimension, sends them to
its partner through distributed shared memory, adds the partner's half, and then runs the
ordinary online softmax and P V_r on its own 256 output columns. Each CTA therefore runs FA4's
well-tuned head-dimension-256 configuration (128 x 64 tiles, two K/V stages, P in registers).

The script edits the source text of `vllm_flash_attn/cute/flash_fwd_sm90.py` in the installed
vLLM 0.28.0 wheel and writes `fa_pair.py` next to this file; run it in the GPU image with
`python -m roofscope.plugins.attn512.make_pair`.

Book: Decoding at the Ridge, Kernel design, Global attention kernel:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/kernel-design/#kern-attention
"""

from __future__ import annotations

from pathlib import Path

DST = Path(__file__).with_name("fa_pair.py")


def _source() -> Path:
    """FA4's SM90 forward kernel in the installed vLLM wheel."""
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vllm is not installed")
    return (
        Path(next(iter(spec.submodule_search_locations)))
        / "vllm_flash_attn/cute/flash_fwd_sm90.py"
    )


def rep(s: str, old: str, new: str, count: int = 1) -> str:
    """Replace old with new in s, asserting it occurs exactly count times."""
    n = s.count(old)
    if n != count:
        raise ValueError(
            f"expected {count} occurrence(s), found {n}: {old[:120]!r}"
        )
    return s.replace(old, new)


def main() -> None:
    """Generate fa_pair.py from the installed FA4 SM90 forward kernel."""
    s = _source().read_text()

    # ---- header: extra imports, the pair scheduler ------------------------------------------
    s = rep(
        s,
        "class FlashAttentionForwardSm90(FlashAttentionForwardBase):",
        '''class PairVarlenScheduler(SingleTileVarlenScheduler):
    """Varlen scheduler for CTA pairs: both CTAs of a cluster get the same (m_block, head, batch)."""

    @staticmethod
    @cute.jit
    def create(params, clc=None, *, loc=None, ip=None):
        tile_idx, split_idx, _ = cute.arch.block_idx()
        return PairVarlenScheduler(params, tile_idx // 2, split_idx, loc=loc, ip=ip)

    @staticmethod
    def get_grid_shape(params, *, loc=None, ip=None):
        g = SingleTileVarlenScheduler.get_grid_shape(params)
        return (g[0] * 2, g[1], g[2])


class FlashAttentionForwardSm90Pair(FlashAttentionForwardBase):''',
    )

    # ---- constructor: cluster of two along x --------------------------------------------------
    s = rep(
        s,
        "        self.cluster_shape_mn = (1, 1)\n",
        "        self.cluster_shape_mn = (2, 1)\n        assert intra_wg_overlap and mma_pv_is_rs and not is_split_kv\n        self.xmode = xmode\n        self.xpipe = xpipe\n        self.xsched = xsched\n        assert not xpipe or xmode == 9\n",
    )
    s = rep(
        s,
        """        is_split_kv: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)""",
        """        is_split_kv: bool = False,
        xmode: int = 2,
        xpipe: bool = False,
        xsched: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)""",
    )

    # ---- shared storage: exchange buffer and its barriers ----------------------------------------
    s = rep(
        s,
        """        mbar_ptr_V_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
""",
        """        mbar_ptr_V_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
        # partial-score exchange: one fp32 fragment per consumer thread, full/empty barrier per WG
        self.xfrag = self.tile_m * self.tile_n // self.num_mma_threads
        self.xslots = 2 if self.xmode in (3, 4, 5, 6, 7, 8, 9, 10) else 1
        self.xdtype = cutlass.Float16 if self.xmode in (7, 9, 10, 11) else Float32
        sX_struct = cute.struct.Align[cute.struct.MemRange[self.xdtype, self.xslots * self.num_mma_threads * self.xfrag], 128]
        mbar_X_struct = cute.struct.MemRange[cutlass.Int64, 6]
""",
    )
    s = rep(
        s,
        """            mbar_ptr_V: mbar_ptr_V_struct
            sV: sV_struct
            sQ: sQ_struct
            sK: sK_struct
            sP: sP_struct
""",
        """            mbar_ptr_V: mbar_ptr_V_struct
            mbar_X: mbar_X_struct
            sV: sV_struct
            sQ: sQ_struct
            sK: sK_struct
            sP: sP_struct
            sX: sX_struct
""",
    )

    s = rep(
        s,
        """        self.use_tma_Q = self.arch >= Arch.sm_90 and not (""",
        """        if const_expr(self.xsched):
            self.use_scheduler_barrier = True
        self.use_tma_Q = self.arch >= Arch.sm_90 and not (""",
    )
    # ---- launch: pair scheduler, cluster ---------------------------------------------------------
    s = rep(
        s,
        """        if const_expr(mCuSeqlensQ is not None or mSeqUsedQ is not None):
            TileScheduler = SingleTileVarlenScheduler
        else:""",
        """        assert mCuSeqlensQ is not None and self.pack_gqa and self.use_tma_Q and mLSE is None
        if const_expr(mCuSeqlensQ is not None or mSeqUsedQ is not None):
            TileScheduler = PairVarlenScheduler
        else:""",
    )
    s = rep(
        s,
        """            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )""",
        """            block=[self.num_threads, 1, 1],
            cluster=(2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )""",
    )

    # ---- kernel: init exchange barriers, rank, final cluster sync ------------------------------
    s = rep(
        s,
        """        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
""",
        """        # Exchange barriers. X_full[slot][wg] at index 2 * slot + wg: one local arrival plus the
        # partner's st.async bytes (modes 0, 4) or four remote arrivals, one per warp of the
        # partner's warp group (modes 2, 3). X_empty[wg] at index 4 + wg (modes 0, 2 only).
        mbar_X = storage.mbar_X.data_ptr()
        full_cnt = 1 if const_expr(self.xmode in (0, 4, 8, 9, 10, 11)) else 4
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(4):
                    cute.arch.mbarrier_init(mbar_X + i, full_cnt)
                cute.arch.mbarrier_init(mbar_X + 4, 4)
                cute.arch.mbarrier_init(mbar_X + 5, 4)
        cute.arch.mbarrier_init_fence()
        hd_rank = cute.arch.block_in_cluster_idx()[0]
        sX = storage.sX.get_tensor(cute.make_layout(self.xslots * self.num_mma_threads * self.xfrag))
        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
""",
    )
    s = rep(
        s,
        """                TileSchedulerCls,
                num_splits,
            )

        else:  # Consumer""",
        """                TileSchedulerCls,
                num_splits,
                hd_rank,
            )

        else:  # Consumer""",
    )
    s = rep(
        s,
        """                fastdiv_mods,
                num_splits,
            )

    @cute.jit
    def load(""",
        """                fastdiv_mods,
                num_splits,
                hd_rank,
                sX,
                mbar_X,
            )
        # neither CTA of the pair may exit while its partner can still write to its shared memory
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.jit
    def load(""",
    )

    # ---- load: this CTA's half of the head dimension ---------------------------------------------
    s = rep(
        s,
        """        TileSchedulerCls: Callable,
        num_splits: Int32 = Int32(1),
    ):
        warp_idx_in_wg""",
        """        TileSchedulerCls: Callable,
        num_splits: Int32 = Int32(1),
        hd_rank: Int32 = Int32(0),
    ):
        warp_idx_in_wg""",
    )
    s = rep(
        s,
        "gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))",
        "gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (m_block, hd_rank))",
    )
    s = rep(
        s,
        "gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (0, 0, None))",
        "gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (0, hd_rank, None))",
    )
    s = rep(
        s,
        "gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (0, 0, None))",
        "gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (0, hd_rank, None))",
    )
    s = rep(
        s,
        "gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))",
        "gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, hd_rank))",
    )
    s = rep(
        s,
        "gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (None, 0))",
        "gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (None, hd_rank))",
    )
    s = rep(
        s,
        """                    paged_kv_manager = PagedKVManager.create(
                        mPageTable,
                        mK,
                        mV,""",
        """                    paged_kv_manager = PagedKVManager.create(
                        mPageTable,
                        cute.domain_offset((0, hd_rank * self.tile_hdim, 0, 0), mK),
                        cute.domain_offset((0, hd_rank * self.tile_hdimv, 0, 0), mV),""",
    )

    # ---- mma: thread the exchange through ---------------------------------------------------------
    s = rep(
        s,
        """        fastdiv_mods=None,
        num_splits: Int32 = Int32(1),
    ):
        aux_tensors = aux_data.tensors""",
        """        fastdiv_mods=None,
        num_splits: Int32 = Int32(1),
        hd_rank: Int32 = Int32(0),
        sX: Optional[cute.Tensor] = None,
        mbar_X=None,
    ):
        aux_tensors = aux_data.tensors
        xchg = partial(self.exchange_S, sX=sX, mbar_X=mbar_X, peer=1 - hd_rank, tidx=tidx)
        xsend = partial(self.xsend, sX=sX, mbar_X=mbar_X, peer=1 - hd_rank, tidx=tidx)
        xrecv = partial(self.xrecv, sX=sX, mbar_X=mbar_X, tidx=tidx)""",
    )
    s = rep(
        s,
        """            check_inf=True,
            scores_scale=scores_scale,
        )
""",
        """            check_inf=True,
            scores_scale=scores_scale,
            xchg=xchg,
        )
        acc_S_cur = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((self.tile_m, self.tile_n)), Float32)
        acc_S_nxt = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((self.tile_m, self.tile_n)), Float32)
        mma_qk_into = partial(sm90_utils.gemm_w_idx, tiled_mma_qk, tCrA=tSrQ, tCrB=tSrK, zero_init=True)
        pipe_bufs = dict(acc_S=acc_S_cur, acc_S_nxt=acc_S_nxt, mma_qk_into=mma_qk_into, xsend=xsend, xrecv=xrecv)
        if const_expr(self.xpipe):
            mma_one_n_block_all = partial(
                self.mma_one_n_block_pipe,
                mma_qk_fn=mma_qk_fn,
                pipeline_k=pipeline_k,
                pipeline_v=pipeline_v,
                acc_O=acc_O,
                tOrP=tOrP,
                smem_copy_params=smem_copy_params,
                check_inf=True,
                scores_scale=scores_scale,
                **pipe_bufs,
            )
""",
    )
    s = rep(
        s,
        """            scores_scale=scores_scale,
            softmax=softmax,
            acc_O=acc_O,
        )
        process_last_half_block""",
        """            scores_scale=scores_scale,
            softmax=softmax,
            acc_O=acc_O,
            xchg=xchg,
        )
        if const_expr(self.xpipe):
            process_first_half_block = partial(
                self.first_half_block_pipe,
                pipeline_k=pipeline_k,
                tOrP=tOrP,
                scores_scale=scores_scale,
                softmax=softmax,
                acc_O=acc_O,
                **pipe_bufs,
            )
        process_last_half_block""",
    )
    # n_block_min known only per work tile
    s = rep(
        s,
        """            n_block_max_orig = n_block_max
            pipeline_q.consumer_wait_w_index_phase(0, q_consumer_phase)""",
        """            n_block_max_orig = n_block_max
            if const_expr(self.xpipe):
                mma_one_n_block = partial(mma_one_n_block, n_block_min=n_block_min)
                process_first_half_block_cur = partial(process_first_half_block, n_block_min=n_block_min)
            else:
                process_first_half_block_cur = process_first_half_block
            pipeline_q.consumer_wait_w_index_phase(0, q_consumer_phase)""",
    )
    s = rep(
        s,
        """                if const_expr(self.intra_wg_overlap):
                    kv_consumer_state = process_first_half_block(
                        n_block=n_block_max - 1,""",
        """                if const_expr(self.intra_wg_overlap):
                    kv_consumer_state = process_first_half_block_cur(
                        n_block=n_block_max - 1,""",
    )
    # epilogue writes this CTA's half of O
    s = rep(
        s,
        """                head_idx,
                batch_idx,
                split_idx,
            )

            tile_scheduler.advance_to_next_work()""",
        """                head_idx,
                batch_idx,
                split_idx,
                hd_rank,
            )

            tile_scheduler.advance_to_next_work()""",
    )

    # first half block: exchange right after the QK GEMM
    s = rep(
        s,
        """        is_first_block: bool = False,
    ):
        \"\"\"Processes the first half block when using intra-warpgroup-overlap\"\"\"

        pipeline_k.consumer_wait(kv_consumer_state, pipeline_k.consumer_try_wait(kv_consumer_state))
        acc_S = mma_qk_fn(B_idx=kv_consumer_state.index, wg_wait=0)
        pipeline_k.consumer_release(kv_consumer_state)
""",
        """        is_first_block: bool = False,
        xchg: Optional[Callable] = None,
    ):
        \"\"\"Processes the first half block when using intra-warpgroup-overlap\"\"\"

        pipeline_k.consumer_wait(kv_consumer_state, pipeline_k.consumer_try_wait(kv_consumer_state))
        acc_S = mma_qk_fn(B_idx=kv_consumer_state.index, wg_wait=0)
        pipeline_k.consumer_release(kv_consumer_state)
        xchg(acc_S, kv_consumer_state.count)
""",
    )
    s = rep(
        s,
        """        mask_fn: Optional[Callable] = None,
        check_inf: cutlass.Constexpr = True,
    ):
        smem_pipe_read_v = smem_pipe_read.clone()""",
        """        mask_fn: Optional[Callable] = None,
        check_inf: cutlass.Constexpr = True,
        xchg: Optional[Callable] = None,
    ):
        smem_pipe_read_v = smem_pipe_read.clone()""",
    )
    s = rep(
        s,
        """        warpgroup.wait_group(1)
        pipeline_k.consumer_release(smem_pipe_read)

        # handle score mods and masking
        if const_expr(score_mod_fn is not None):
            score_mod_fn(acc_S, n_block=n_block, seqlen=seqlen)
        if const_expr(mask_fn is not None):
            mask_fn(acc_S=acc_S, n_block=n_block)
        # if cute.arch.thread_idx()[0] == 128: cute.print_tensor(layout_utils.reshape_acc_to_mn(acc_S))
""",
        """        warpgroup.wait_group(1)
        pipeline_k.consumer_release(smem_pipe_read)
        xchg(acc_S, smem_pipe_read.count)

        # handle score mods and masking
        if const_expr(score_mod_fn is not None):
            score_mod_fn(acc_S, n_block=n_block, seqlen=seqlen)
        if const_expr(mask_fn is not None):
            mask_fn(acc_S=acc_S, n_block=n_block)
""",
    )
    # mma_one_n_block (non-overlap path) is never used by the pair kernel; accept the kwarg
    s = rep(
        s,
        """        is_first_n_block: cutlass.Constexpr = False,
        check_inf: cutlass.Constexpr = True,
    ):
        pipeline_k.consumer_wait(smem_pipe_read, pipeline_k.consumer_try_wait(smem_pipe_read))""",
        """        is_first_n_block: cutlass.Constexpr = False,
        check_inf: cutlass.Constexpr = True,
        xchg: Optional[Callable] = None,
    ):
        pipeline_k.consumer_wait(smem_pipe_read, pipeline_k.consumer_try_wait(smem_pipe_read))""",
    )

    # ---- the exchange itself and the epilogue with a head-dimension offset -------------------------
    s = rep(
        s,
        """    @cute.jit
    def mma_init(self):""",
        '''    @cute.jit
    def exchange_S(self, acc_S: cute.Tensor, count: Int32, sX: cute.Tensor, mbar_X, peer: Int32, tidx: Int32):
        """S <- S + S_partner. acc_S holds this thread's fragment of the partial scores over this
        CTA's half of the head dimension; the partner thread with the same index holds the same
        (row, column) entries over the other half. Exchange number `count` uses barrier phase
        count % 2; one buffer per CTA, so a thread first waits until the partner has read what
        this thread wrote at the previous exchange."""
        wg = tidx // self.num_threads_per_warp_group
        tid_wg = tidx % self.num_threads_per_warp_group
        nfrag = self.xfrag
        if const_expr(self.xslots == 1):
            slot = Int32(0)
            par = count % 2
        else:
            slot = count % 2
            par = (count // 2) % 2
        full = mbar_X + 2 * slot + wg
        empty = mbar_X + 4 + wg
        base = (slot * self.num_mma_threads + tidx) * nfrag
        if const_expr(self.xmode != 1):
            if const_expr(self.xmode in (0, 2, 11)):
                # one buffer: the partner must have consumed my previous fragment
                cute.arch.mbarrier_wait(empty, par ^ 1)
            if const_expr(self.xmode in (0, 4, 8, 9, 10, 11)):
                if tid_wg == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full, self.num_threads_per_warp_group * nfrag * (self.xdtype.width // 8) // (2 if const_expr(self.xmode == 10) else 1))
            if const_expr(self.xmode in (0, 4)):
                acc_i32 = cute.recast_tensor(acc_S, cutlass.Int32)
                for i in cutlass.range_constexpr(nfrag):
                    cute.arch.store_async_dsmem(sX.iterator + base + i, acc_i32[i], full, peer)
            elif const_expr(self.xmode in (8, 9, 10, 11)):
                # st.async.v4 (16-byte) stores into the partner's buffer, completion by tx bytes
                src = acc_S
                if const_expr(self.xmode in (9, 10, 11)):
                    src = cute.make_rmem_tensor((nfrag,), cutlass.Float16)
                    src.store(acc_S.load().to(cutlass.Float16))
                vec = 128 // self.xdtype.width
                atom = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), self.xdtype, num_bits_per_copy=128)
                nsend = nfrag // 2 if const_expr(self.xmode == 10) else nfrag
                srcv = cute.make_tensor(src.iterator, cute.make_layout((vec, nsend // vec), stride=(1, vec)))
                dstv = cute.make_tensor(cute.arch.map_dsmem_ptr((sX.iterator + base).align(16), peer),
                                        cute.make_layout((vec, nsend // vec), stride=(1, vec)))
                cute.copy(atom, srcv, dstv, mbar_ptr=cute.arch.map_dsmem_ptr(full, peer))
            else:
                # plain (vectorisable) stores into the partner's shared memory, a release fence,
                # then one remote arrival per warp on the partner's X_full
                if const_expr(self.xmode != 6):
                    rX = cute.make_tensor(cute.arch.map_dsmem_ptr((sX.iterator + base).align(16), peer),
                                          cute.make_layout(nfrag))
                    if const_expr(self.xmode == 7):
                        h = cute.make_rmem_tensor((nfrag,), cutlass.Float16)
                        h.store(acc_S.load().to(cutlass.Float16))
                        cute.autovec_copy(h, rX)
                    else:
                        cute.autovec_copy(acc_S, rX)
                if const_expr(self.xmode != 5):
                    cute.arch.fence_acq_rel_cluster()
                cute.arch.sync_warp()
                if cute.arch.lane_idx() == 0:
                    cute.arch.mbarrier_arrive(full, peer)
            # wait for the partner's fragment and add it
            cute.arch.mbarrier_wait(full, par)
            for i in cutlass.range_constexpr(nfrag):
                acc_S[i] = acc_S[i] + Float32(sX[base + i])
            if const_expr(self.xmode in (0, 2, 11)):
                # release my buffer to the partner: one remote arrival per warp
                cute.arch.fence_acq_rel_cluster()
                cute.arch.sync_warp()
                if cute.arch.lane_idx() == 0:
                    cute.arch.mbarrier_arrive(empty, peer)

    @cute.jit
    def xsend(self, acc_S: cute.Tensor, count: Int32, sX: cute.Tensor, mbar_X, peer: Int32, tidx: Int32):
        """Arm my X_full for the partner's fragment of exchange `count` and push mine (fp16,
        st.async.v4) into the partner's buffer slot count % 2."""
        wg = tidx // self.num_threads_per_warp_group
        tid_wg = tidx % self.num_threads_per_warp_group
        nfrag = self.xfrag
        slot = count % 2
        full = mbar_X + 2 * slot + wg
        base = (slot * self.num_mma_threads + tidx) * nfrag
        if tid_wg == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(full, self.num_threads_per_warp_group * nfrag * 2)
        src = cute.make_rmem_tensor((nfrag,), cutlass.Float16)
        src.store(acc_S.load().to(cutlass.Float16))
        atom = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), cutlass.Float16, num_bits_per_copy=128)
        srcv = cute.make_tensor(src.iterator, cute.make_layout((8, nfrag // 8), stride=(1, 8)))
        dstv = cute.make_tensor(cute.arch.map_dsmem_ptr((sX.iterator + base).align(16), peer),
                                cute.make_layout((8, nfrag // 8), stride=(1, 8)))
        cute.copy(atom, srcv, dstv, mbar_ptr=cute.arch.map_dsmem_ptr(full, peer))

    @cute.jit
    def xrecv(self, acc_S: cute.Tensor, count: Int32, sX: cute.Tensor, mbar_X, tidx: Int32):
        """Wait for the partner's fragment of exchange `count` and add it to acc_S."""
        wg = tidx // self.num_threads_per_warp_group
        nfrag = self.xfrag
        slot = count % 2
        par = (count // 2) % 2
        full = mbar_X + 2 * slot + wg
        base = (slot * self.num_mma_threads + tidx) * nfrag
        cute.arch.mbarrier_wait(full, par)
        for i in cutlass.range_constexpr(nfrag):
            acc_S[i] = acc_S[i] + Float32(sX[base + i])

    @cute.jit
    def first_half_block_pipe(
        self,
        n_block: Int32,
        kv_consumer_state,
        pipeline_k,
        tOrP: cute.Tensor,
        softmax: Softmax,
        seqlen: SeqlenInfoQK,
        scores_scale: Optional[cute.Tensor] = None,
        acc_O: Optional[cute.Tensor] = None,
        mask_fn: Callable = None,
        score_mod_fn: Optional[Callable] = None,
        is_first_block: bool = False,
        n_block_min: Int32 = Int32(0),
        acc_S: Optional[cute.Tensor] = None,
        acc_S_nxt: Optional[cute.Tensor] = None,
        mma_qk_into: Optional[Callable] = None,
        xsend: Optional[Callable] = None,
        xrecv: Optional[Callable] = None,
    ):
        """First block, software-pipelined: QK(b0), send; issue QK(b1); receive b0 while QK(b1)
        runs; softmax(b0); send b1. On return acc_S holds the sent partial S(b1)."""
        pipeline_k.consumer_wait(kv_consumer_state, pipeline_k.consumer_try_wait(kv_consumer_state))
        mma_qk_into(acc=acc_S, B_idx=kv_consumer_state.index, wg_wait=0)
        pipeline_k.consumer_release(kv_consumer_state)
        xsend(acc_S, kv_consumer_state.count)
        has_next = n_block > n_block_min
        st_n = kv_consumer_state.clone()
        st_n.advance()
        if has_next:
            pipeline_k.consumer_wait(st_n, pipeline_k.consumer_try_wait(st_n))
            mma_qk_into(acc=acc_S_nxt, B_idx=st_n.index, wg_wait=-1)
        xrecv(acc_S, kv_consumer_state.count)
        if const_expr(mask_fn is not None):
            mask_fn(acc_S, n_block=n_block, mask_seqlen=True)
        row_scale = softmax.online_softmax(acc_S, is_first=True)
        if has_next:
            warpgroup.wait_group(0)
            pipeline_k.consumer_release(st_n)
            xsend(acc_S_nxt, st_n.count)
        tOrP_acc = layout_utils.reshape_acc_to_frgA(acc_S)
        utils.cvt_f16(tOrP_acc, tOrP)
        acc_O.fill(0.0)
        scores_scale.store(row_scale.load())
        if has_next:
            acc_S.store(acc_S_nxt.load())
        return kv_consumer_state

    @cute.jit
    def mma_one_n_block_pipe(
        self,
        smem_pipe_read,
        n_block: Int32,
        mma_qk_fn: Callable,
        mma_pv_fn: Callable,
        pipeline_k,
        pipeline_v,
        acc_O: cute.Tensor,
        tOrP: cute.Tensor,
        smem_copy_params: SimpleNamespace,
        softmax: Softmax,
        seqlen: SeqlenInfoQK,
        scores_scale: Optional[cute.Tensor] = None,
        score_mod_fn: Optional[Callable] = None,
        mask_fn: Optional[Callable] = None,
        check_inf: cutlass.Constexpr = True,
        n_block_min: Int32 = Int32(0),
        acc_S: Optional[cute.Tensor] = None,
        acc_S_nxt: Optional[cute.Tensor] = None,
        mma_qk_into: Optional[Callable] = None,
        xsend: Optional[Callable] = None,
        xrecv: Optional[Callable] = None,
    ):
        """Block n_block, software-pipelined. On entry acc_S holds the partial S(n_block), already
        sent; K(n_block) is consumed. Issue QK(next) and PV(previous), receive the partner's
        S(n_block) while both run on the tensor cores, softmax, then send S(next)."""
        smem_pipe_read_v = smem_pipe_read.clone()
        smem_pipe_read.advance()
        has_next = n_block > n_block_min
        st_n = smem_pipe_read.clone()
        st_n.advance()
        if has_next:
            pipeline_k.consumer_wait(st_n, pipeline_k.consumer_try_wait(st_n))
            mma_qk_into(acc=acc_S_nxt, B_idx=st_n.index, wg_wait=-1)
        softmax.rescale_O(acc_O, scores_scale)
        pipeline_v.consumer_wait(smem_pipe_read_v, pipeline_v.consumer_try_wait(smem_pipe_read_v))
        mma_pv_fn(B_idx=smem_pipe_read_v.index, wg_wait=-1)
        xrecv(acc_S, smem_pipe_read.count)
        if const_expr(mask_fn is not None):
            mask_fn(acc_S=acc_S, n_block=n_block)
        row_scale = softmax.online_softmax(acc_S, check_inf=check_inf)
        if has_next:
            warpgroup.wait_group(1)
            pipeline_k.consumer_release(st_n)
            xsend(acc_S_nxt, st_n.count)
        warpgroup.wait_group(0)
        pipeline_v.consumer_release(smem_pipe_read_v)
        tOrP_acc = layout_utils.reshape_acc_to_frgA(acc_S)
        utils.cvt_f16(tOrP_acc, tOrP)
        scores_scale.store(row_scale.load())
        if has_next:
            acc_S.store(acc_S_nxt.load())
        return smem_pipe_read

    @cute.jit
    def epilogue(
        self,
        acc_O: cute.Tensor,
        lse: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        sO: cute.Tensor,
        seqlen: SeqlenInfoQK,
        gmem_tiled_copy_O: cute.TiledCopy,
        tma_atom_O: Optional[cute.CopyAtom],
        tiled_mma: cute.TiledMma,
        tidx: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        split_idx: Int32 = Int32(0),
        hd_rank: Int32 = Int32(0),
    ):
        """Base-class epilogue, TMA path only, writing this CTA's 256 columns of O."""
        rO = cute.make_fragment_like(acc_O, self.dtype)
        rO.store(acc_O.load().to(self.dtype))
        cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=self.num_epilogue_threads)
        smem_copy_atom_O = utils.get_smem_store_atom(self.arch.major * 10 + self.arch.minor, self.dtype)
        smem_thr_copy_O = cute.make_tiled_copy_C(smem_copy_atom_O, tiled_mma).get_slice(tidx)
        taccOrO = smem_thr_copy_O.retile(rO)
        taccOsO = smem_thr_copy_O.partition_D(sO)
        cute.copy(smem_copy_atom_O, taccOrO, taccOsO)
        ragged = self.use_tma_O and (seqlen.has_cu_seqlens_q or seqlen.has_seqused_q)
        mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3, ragged=ragged)[None, None, head_idx]
        cute.arch.fence_view_async_shared()
        cute.arch.barrier_arrive(
            barrier_id=int(NamedBarrierFwd.Epilogue),
            number_of_threads=self.num_epilogue_threads + cute.arch.WARP_SIZE,
        )
        gO = cute.local_tile(mO_cur, (self.tile_m, self.tile_hdimv), (m_block, hd_rank))
        store_O, _, _ = copy_utils.tma_get_copy_fn(tma_atom_O, 0, cute.make_layout(1), sO, gO, single_stage=True)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 4:
            cute.arch.barrier(
                barrier_id=int(NamedBarrierFwd.Epilogue),
                number_of_threads=self.num_epilogue_threads + cute.arch.WARP_SIZE,
            )
            store_O()
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def mma_init(self):''',
    )
    DST.write_text(s)
    print("wrote", DST, len(s.splitlines()), "lines")


if __name__ == "__main__":
    main()
