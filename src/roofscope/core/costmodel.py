"""FLOPs and HBM bytes of one forward pass, and its roofline time: the book's calculator.

This module is a line-by-line port of the calculator of *Decoding at the Ridge* (its JavaScript
functions `pass`, `passTime` and `steady`); `tests/core/test_costmodel_js.py` checks it against the
JavaScript to 1e-9 relative, so the names follow the JavaScript. It covers a mixture-of-experts
transformer decoded autoregressively (AR) or by block diffusion (TD).

Every pass is split into **cost classes**, so that a measured trace can be compared class by
class:

    dense   attention projections, dense MLP, router (plus norms and activations)
    expert  routed experts
    attnG   global (full) attention
    attnW   sliding-window attention
    attnS   sparse-attention core       (DSA-style variants only)
    index   sparse-attention indexer    (DSA-style variants only)
    head    vocabulary head, self-conditioning soft embedding and MLP

Model fields (`Model`, `Layer`):

    d       hidden size                      V       vocabulary size
    window  sliding-window length            fD      dense MLP width (0: none)
    E       routed experts per layer         k       experts per token
    fE      expert MLP width                 fSC     self-conditioning MLP width (TD)
    nq, nkv query and key-value heads        h       head dimension
    kv_shared  the layer stores K = V once projected (Gemma 4's global layers)

Decoding setup (`Work`): batch B, prompt P, generation G, canvas b, denoising steps S, depth
factor r, and the passes over the logits per sampled position, lambdaAR and lambdaTD. Byte widths
and switches are in `Opts`.

Units: FLOPs, bytes, seconds. Parameters are counted in elements and converted to bytes by `Opts`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from roofscope.core.hardware import DATASHEETS

CLASSES = ("dense", "expert", "attnG", "attnW", "attnS", "index", "head")
INF = math.inf


# ---------------------------------------------------------------------------- model


@dataclass(frozen=True)
class Layer:
    """Attention geometry of a single transformer layer."""

    attn: str  # 'global' | 'sliding' | 'sparse'
    nq: int
    nkv: int
    h: int
    kv_shared: bool = False  # K = V (one projected tensor)


@dataclass(frozen=True)
class Sparse:
    """Sparse-attention and indexer parameters for DSA-style layers."""

    m: int = 2048
    beta: int = 64
    eta: float = 1.0
    HI: int = 8
    hI: int = 128
    sI: float = 1.0


@dataclass(frozen=True)
class Model:
    """Transformer backbone architecture for the book's cost calculator."""

    name: str
    d: int
    V: int
    window: float
    fD: int  # dense MLP intermediate size (0: none)
    E: int  # experts per layer (0: dense model)
    k: int  # experts per token
    fE: int  # expert intermediate size
    fSC: int  # self-conditioning MLP intermediate size
    self_cond: bool
    tied: bool
    layers: tuple[Layer, ...]
    sparse: Sparse | None = None

    @property
    def L(self) -> int:
        """Number of layers in the model."""
        return len(self.layers)


def gemma4_26b(name: str = "gemma4-26b-a4b", self_cond: bool = True) -> Model:
    """Gemma 4 26B-A4B text backbone (the shapes the book uses); layers 6, 12, ..., 30 are global."""
    layers = tuple(
        Layer("global", 16, 2, 512, True)
        if i % 6 == 0
        else Layer("sliding", 16, 8, 256, False)
        for i in range(1, 31)
    )
    return Model(
        name,
        d=2816,
        V=262144,
        window=1024,
        fD=2112,
        E=128,
        k=8,
        fE=704,
        fSC=2112,
        self_cond=self_cond,
        tied=True,
        layers=layers,
    )


def sparsify(m: Model, sp: Sparse | None = None) -> Model:
    """Return a copy of `m` with global attention layers replaced by sparse."""
    return replace(
        m,
        sparse=sp or Sparse(),
        layers=tuple(
            replace(layer, attn="sparse") if layer.attn == "global" else layer
            for layer in m.layers
        ),
    )


# ---------------------------------------------------------------------------- options


@dataclass(frozen=True)
class Opts:
    """Byte widths and modelling switches (the calculator's `o`)."""

    bw: float = 2  # bytes per linear-layer weight
    bwOther: float = 2  # bytes per other weight (norms, router, embeddings)
    bkv: float = 2  # bytes per KV element
    ba: float = (
        0  # bytes per activation element moved through HBM (0: fused, on-chip)
    )
    bl: float = (
        2  # bytes per logit and probability (BF16, as in the fused sampler)
    )
    kvOnce: bool = False  # K = V layers store the tensor once
    rkv: float = 1  # KV re-read factor
    honourWindow: bool = True


@dataclass(frozen=True)
class Work:
    """Decoding setup (the calculator's `w`)."""

    B: int = 1
    P: int = 1024
    G: int = 8192
    b: int = 256
    S: int = 14
    r: float = 1.0
    lambdaAR: float = 2
    lambdaTD: float = 5


@dataclass(frozen=True)
class HW:
    """Hardware peak rates and timing mode for the cost calculator."""

    name: str
    peak: float  # dense BF16 matmul FLOP/s
    bw: float  # HBM bytes/s
    mem: float = 0.0
    fp8: bool = False
    kernels: str = "whole"  # 'whole' | 'sum'
    peak_fp8: float | None = None  # None -> 2 * peak (calculator default)

    @property
    def peakFp8(self) -> float:
        """Dense FP8 matmul throughput in FLOP/s (defaults to `2 * peak`)."""
        return self.peak_fp8 if self.peak_fp8 is not None else 2 * self.peak

    @property
    def ridge(self) -> float:
        """BF16 arithmetic intensity ridge point in FLOP/byte."""
        return self.peak / self.bw


def _calculator_hw(key: str) -> HW:
    sheet = DATASHEETS[key]
    # A100 has no FP8 tensor cores; Hopper/Blackwell keep 2 * peak for JS parity.
    peak_fp8 = sheet.bf16_flops if sheet.fp8_flops is None else None
    return HW(
        sheet.name,
        sheet.bf16_flops,
        sheet.hbm_bytes_per_s,
        sheet.memory_bytes,
        peak_fp8=peak_fp8,
    )


#: The machines of the calculator, from the datasheets. Note that the calculator takes the FP8 rate
#: as twice the BF16 rate (`HW.peakFp8`), 1,978 TFLOP/s on Hopper, where the datasheet says 1,979.
HARDWARE = {
    key: _calculator_hw(key) for key in ("h200", "h100", "b200", "a100")
}


# ---------------------------------------------------------------------------- shapes


def kappa(layer: Layer) -> int:
    """Return the number of K/V projection tensors per layer (1 if shared)."""
    return 1 if layer.kv_shared else 2


def cache_tensors(layer: Layer, o: Opts) -> int:
    """Return the number of cached KV tensors per layer (1 or 2)."""
    return 1 if (layer.kv_shared and o.kvOnce) else 2


def attn_params(m: Model, layer: Layer) -> float:
    """Return the attention projection parameter count for one layer."""
    p = m.d * layer.h * (2 * layer.nq + kappa(layer) * layer.nkv)
    if layer.attn == "sparse":
        assert m.sparse is not None
        p += 2 * m.d * m.sparse.HI * m.sparse.hI
    return p


def dense_params(m: Model) -> float:
    """Return the dense MLP parameter count for one layer."""
    return 3 * m.d * m.fD


def expert_params(m: Model) -> float:
    """Return the parameter count of a single routed expert."""
    return 3 * m.d * m.fE


def router_params(m: Model) -> float:
    """Return the MoE router weight parameter count for one layer."""
    return m.d * m.E


def misc_params(m: Model, layer: Layer) -> float:
    """Return the norm, bias, and scalar parameter count for one layer."""
    return 8 * m.d + m.E + 2 * layer.h + 1


def sc_params(m: Model) -> float:
    """Return the self-conditioning MLP parameter count."""
    return 3 * m.d * m.fSC + m.d


def distinct_experts(m: Model, N: float) -> float:
    """Expected distinct experts touched by N tokens, each picking a uniform k-subset of E."""
    return m.E * (1 - (1 - m.k / m.E) ** N) if m.E > 0 else 0.0


def sum_min(a: float, z: float, W: float) -> float:
    """sum_{c=a}^{z} min(c, W) for integers a <= z (W may be inf)."""
    if z < a:
        return 0.0
    if z <= W:
        return (a + z) * (z - a + 1) / 2
    if a >= W:
        return (z - a + 1) * W
    return (a + W) * (W - a + 1) / 2 + (z - W) * W


def reach(m: Model, layer: Layer, o: Opts) -> float:
    """Return the maximum past-key reach for a layer (infinite if global)."""
    return m.window - 1 if (layer.attn == "sliding" and o.honourWindow) else INF


def attended_keys(
    m: Model, layer: Layer, C: float, n: int, mask: str, o: Opts
) -> float:
    """Return total attended (query, key) pairs per sequence for a layer."""
    W = reach(m, layer, o)
    return (
        sum_min(C, C + n - 1, W)
        + n
        + (sum_min(0, n - 1, W) if mask == "bidir" else 0)
    )


def sparse_read(m: Model, C: float, n: int) -> float:
    """Return expected distinct cached tokens read by sparse attention."""
    sp = m.sparse
    assert sp is not None
    if C <= sp.m:
        return C
    return C * (1 - (1 - sp.m / C) ** max(1, sp.eta * n))


def sparse_keys(m: Model, C: float, n: int, mask: str) -> float:
    """Return attended (query, key) pairs per sequence in sparse attention."""
    assert m.sparse is not None
    msel = m.sparse.m
    return (
        n * min(C + n, msel) if mask == "bidir" else sum_min(C + 1, C + n, msel)
    )


def act_per_token(m: Model, layer: Layer) -> float:
    """Return HBM activation elements moved per token in one layer."""
    return (
        23 * m.d
        + layer.h * (6 * layer.nq + 4 * kappa(layer) * layer.nkv)
        + 2 * m.fD
        + m.k * (3 * m.d + 2 * m.fE)
        + m.E
        + 2 * m.k
    )


# ---------------------------------------------------------------------------- one pass


@dataclass(frozen=True)
class PassSpec:
    """Specification of one forward pass (batch, tokens, context, mask)."""

    B: int
    n: int
    C: float
    mask: str  # 'causal' | 'bidir'
    logits: int  # logit rows per sequence
    softEmb: bool
    scMlp: bool
    kvWrite: int
    lam: float
    depth: float = 1.0
    U: float | None = None  # override: measured distinct experts per layer


@dataclass
class PassCost:
    """FLOPs, HBM bytes, and per-class breakdown of one forward pass."""

    F: float
    Q: float
    flin: float
    fatt: float
    fhead: float
    fsc: float
    qw: float
    qkvr: float
    qkvw: float
    qact: float
    qio: float
    U: float
    cls: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def AI(self) -> float:
        """Overall arithmetic intensity of the pass in FLOP/byte."""
        return self.F / self.Q


def pass_cost(m: Model, p: PassSpec, o: Opts) -> PassCost:
    """Compute FLOPs and HBM bytes for one forward pass of `m`."""
    N = p.B * p.n
    U = distinct_experts(m, N) if p.U is None else p.U
    cls = {c: {"F": 0.0, "Q": 0.0} for c in CLASSES}
    kv = {c: {"r": 0.0, "w": 0.0} for c in ("attnG", "attnW", "attnS", "index")}
    flin = fatt = 0.0
    wDense = wExpert = wDenseOther = 0.0
    normW = m.d if p.logits > 0 else 0
    kvR = kvW = act = 0.0
    for layer in m.layers:
        fd = (
            2 * N * (attn_params(m, layer) + dense_params(m) + router_params(m))
        )
        fe = 2 * N * m.k * expert_params(m)
        flin += fd + fe
        cls["dense"]["F"] += fd
        cls["expert"]["F"] += fe
        sparse = layer.attn == "sparse"
        keys = (
            sparse_keys(m, p.C, p.n, p.mask)
            if sparse
            else attended_keys(m, layer, p.C, p.n, p.mask, o)
        )
        fa = 4 * layer.nq * layer.h * p.B * keys
        fatt += fa
        if sparse:
            assert m.sparse is not None
            fi = (
                2
                * m.sparse.HI
                * m.sparse.hI
                * p.B
                * attended_keys(m, layer, p.C, p.n, p.mask, o)
            )
            fatt += fi
            cls["index"]["F"] += fi
            idx_tok = m.sparse.HI * m.sparse.hI * (m.sparse.sI / o.bkv)
            kv["index"]["r"] += p.B * p.C * idx_tok
            kv["index"]["w"] += p.B * p.kvWrite * idx_tok
        wDense += attn_params(m, layer) + dense_params(m)
        wExpert += U * expert_params(m)
        wDenseOther += router_params(m) + misc_params(m, layer)
        cached = (
            sparse_read(m, p.C, p.n) if sparse else min(p.C, reach(m, layer, o))
        )
        per_tok = cache_tensors(layer, o) * layer.nkv * layer.h
        kvR += p.B * cached * per_tok
        kvW += p.B * p.kvWrite * per_tok
        c = (
            "attnS"
            if sparse
            else (
                "attnW"
                if (layer.attn == "sliding" and o.honourWindow)
                else "attnG"
            )
        )
        cls[c]["F"] += fa
        kv[c]["r"] += p.B * cached * per_tok
        kv[c]["w"] += p.B * p.kvWrite * per_tok
        act += N * act_per_token(m, layer)
    dep = p.depth
    flin *= dep
    fatt *= dep
    kvR *= dep
    kvW *= dep
    act *= dep
    for c in ("attnG", "attnW", "attnS", "index"):
        kv[c]["r"] *= dep
        kv[c]["w"] *= dep
    for c in ("dense", "expert", "attnG", "attnW", "attnS", "index"):
        cls[c]["F"] *= dep
    kvR += kv["index"]["r"]
    kvW += kv["index"]["w"]
    wDense *= dep
    wExpert *= dep
    wDenseOther *= dep
    wLin = wDense + wExpert
    wOther = wDenseOther + normW
    fhead = 2 * m.d * m.V * p.B * p.logits
    soft = p.softEmb and m.self_cond
    scm = p.scMlp and m.self_cond
    fsc = N * ((2 * m.V * m.d if soft else 0) + (6 * m.d * m.fSC if scm else 0))
    emb_reads = (1 if p.logits > 0 else 0) + (1 if soft else 0)
    wHead = emb_reads * m.V * m.d + (sc_params(m) if scm else 0)
    wOther += wHead
    qw = wLin * o.bw + wOther * o.bwOther
    qkvr = kvR * o.rkv * o.bkv
    qkvw = kvW * o.bkv
    scAct = N * (8 * m.d + 2 * m.fSC) if scm else 0
    qact = (act + 2 * p.B * p.logits * m.d + scAct) * o.ba
    ioHead = p.B * p.logits * (m.d * o.ba + p.lam * m.V * o.bl)
    qio = N * m.d * o.bwOther + ioHead
    for c in ("attnG", "attnW", "attnS", "index"):
        cls[c]["Q"] = kv[c]["r"] * o.rkv * o.bkv + kv[c]["w"] * o.bkv
    cls["dense"]["Q"] = (
        wDense * o.bw
        + (wDenseOther + normW) * o.bwOther
        + act * o.ba
        + N * m.d * o.bwOther
    )
    cls["expert"]["Q"] = wExpert * o.bw
    cls["head"]["F"] = fhead + fsc
    cls["head"]["Q"] = (
        wHead * o.bwOther + (2 * p.B * p.logits * m.d + scAct) * o.ba + ioHead
    )
    F = flin + fatt + fhead + fsc
    Q = qw + qkvr + qkvw + qact + qio
    return PassCost(
        F, Q, flin, fatt, fhead, fsc, qw, qkvr, qkvw, qact, qio, U, cls
    )


# ---------------------------------------------------------------------------- schedules


def ar_decode(w: Work, C: float, U: float | None = None) -> PassSpec:
    """Build the pass specification for one autoregressive decode step."""
    return PassSpec(w.B, 1, C, "causal", 1, False, False, 1, w.lambdaAR, U=U)


def td_denoise(w: Work, C: float, j: int, U: float | None = None) -> PassSpec:
    """Build the pass specification for denoising step `j` of a TD canvas."""
    return PassSpec(
        w.B, w.b, C, "bidir", w.b, j > 0, True, 0, w.lambdaTD, depth=w.r, U=U
    )


def td_commit(w: Work, C: float, U: float | None = None) -> PassSpec:
    """Build the pass specification for the KV-commit pass of a TD canvas."""
    return PassSpec(w.B, w.b, C, "causal", 0, False, False, w.b, 0, U=U)


# ---------------------------------------------------------------------------- timing


@dataclass
class PassTime:
    """Roofline timing and compute/memory bound breakdown of one pass."""

    t: float
    tc: float
    tm: float
    tWhole: float
    tSum: float
    cls: dict[str, dict[str, Any]]
    compute: bool
    ratio: float


def pass_time(r: PassCost, hw: HW) -> PassTime:
    """Compute roofline execution time and bounds for a pass on `hw`."""
    fFast = r.flin if hw.fp8 else 0.0
    tc = fFast / hw.peakFp8 + (r.F - fFast) / hw.peak
    tm = r.Q / hw.bw
    tWhole = max(tc, tm)
    cls: dict[str, dict[str, Any]] = {}
    tSum = 0.0
    for c in CLASSES:
        k = r.cls[c]
        peak = hw.peakFp8 if (hw.fp8 and c in ("dense", "expert")) else hw.peak
        ctc, ctm = k["F"] / peak, k["Q"] / hw.bw
        t = max(ctc, ctm)
        bound = (
            ("compute" if ctc >= ctm else "memory")
            if (k["F"] > 0 or k["Q"] > 0)
            else "none"
        )
        cls[c] = {
            "t": t,
            "tc": ctc,
            "tm": ctm,
            "bound": bound,
            "F": k["F"],
            "Q": k["Q"],
        }
        tSum += t
    s = hw.kernels == "sum"
    all_compute = all(
        cls[c]["bound"] != "memory"
        or (r.cls[c]["F"] == 0 and r.cls[c]["Q"] == 0)
        for c in CLASSES
    )
    if s:
        rat = [
            cls[c]["tc"] / cls[c]["tm"]
            for c in CLASSES
            if r.cls[c]["Q"] > 0 and r.cls[c]["F"] > 0
        ]
        ratio = min(rat) if rat else INF
    else:
        ratio = tc / tm
    return PassTime(
        tSum if s else tWhole,
        tc,
        tm,
        tWhole,
        tSum,
        cls,
        all_compute if s else tc >= tm,
        ratio,
    )


def steady(m: Model, w: Work, o: Opts, hw: HW, C: float) -> dict[str, Any]:
    """Exact gain at one context C: b * t_AR(C) over the roofline time of one canvas at C."""
    ar_pass = pass_cost(m, ar_decode(w, C), o)
    ar = pass_time(ar_pass, hw)
    d1 = pass_time(pass_cost(m, td_denoise(w, C, 1), o), hw)
    d0 = pass_time(pass_cost(m, td_denoise(w, C, 0), o), hw)
    cm = pass_time(pass_cost(m, td_commit(w, C), o), hw)
    canvas = d0.t + (w.S - 1) * d1.t + cm.t
    return {
        "gain": w.b * ar.t / canvas,
        "ar": ar,
        "d0": d0,
        "d1": d1,
        "cm": cm,
        "canvas": canvas,
        "arCompute": ar.compute,
        "tdCompute": d1.compute,
    }


# ---------------------------------------------------------------------------- per-step predictions


def predict_step(
    m: Model,
    mode: str,
    B: int,
    C: float,
    hw: HW,
    o: Opts = Opts(),
    w: Work | None = None,
    U: float | None = None,
) -> dict[str, Any]:
    """Roofline prediction of one engine step, averaged over a canvas for TD.

    An AR step decodes one token for each of B sequences. A TD canvas is S denoising passes
    (the first without the soft embedding) and one commit pass; an engine step is one pass, so
    the per-step average is the canvas time over S + 1. `U` overrides the expected number of
    distinct experts per layer (for 'measured routing' predictions).
    Returns per-class FLOPs, bytes and roofline time per step, the step time under both timing
    rules, and the tokens produced per step.
    """
    w = replace(w or Work(), B=B)
    if mode == "ar":
        parts = [(1.0, pass_cost(m, ar_decode(w, C, U), o))]
        tokens = B
        steps = 1
    else:
        if w.S < 1:
            raise ValueError(f"denoise_steps S must be >= 1, got {w.S}")
        parts = [
            (1.0, pass_cost(m, td_denoise(w, C, 0, U), o)),
            (w.S - 1.0, pass_cost(m, td_denoise(w, C, 1, U), o)),
            (1.0, pass_cost(m, td_commit(w, C, U), o)),
        ]
        tokens = B * w.b
        steps = w.S + 1
    cls: dict[str, dict[str, Any]] = {
        c: {"F": 0.0, "Q": 0.0, "t": 0.0} for c in CLASSES
    }
    t_whole = t_sum = F = Q = 0.0
    for mult, pc in parts:
        pt = pass_time(pc, replace(hw, kernels="whole"))
        t_whole += mult * pt.tWhole
        t_sum += mult * pt.tSum
        F += mult * pc.F
        Q += mult * pc.Q
        for c in CLASSES:
            cls[c]["F"] += mult * pc.cls[c]["F"]
            cls[c]["Q"] += mult * pc.cls[c]["Q"]
            cls[c]["t"] += mult * pt.cls[c]["t"]
    for c in CLASSES:
        for k in ("F", "Q", "t"):
            cls[c][k] /= steps
        peak = hw.peakFp8 if (hw.fp8 and c in ("dense", "expert")) else hw.peak
        f_val, q_val = cls[c]["F"], cls[c]["Q"]
        if f_val == 0.0 and q_val == 0.0:
            cls[c]["bound"] = "none"
        else:
            cls[c]["bound"] = (
                "compute" if f_val / peak >= q_val / hw.bw else "memory"
            )
    return {
        "mode": mode,
        "B": B,
        "C": C,
        "F": F / steps,
        "Q": Q / steps,
        "t_whole": t_whole / steps,
        "t_sum": t_sum / steps,
        "tokens_per_step": tokens / steps,
        "cls": cls,
        "U": parts[0][1].U,
    }
