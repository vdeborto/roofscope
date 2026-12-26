// Exact matmul-FLOP and HBM-traffic model for an MoE transformer decoded either
// autoregressively (AR) or by block diffusion (TD, DiffusionGemma-style).
// Every quantity follows the formulas in the accompanying note, term by term.
(function (root) {
  'use strict';

  // Gemma 4 26B-A4B text backbone, read from google/diffusiongemma-26B-A4B-it
  // (config.json + safetensors headers). Layers 6, 12, 18, 24, 30 are global.
  function gemma4_26b() {
    const layers = [];
    for (let i = 1; i <= 30; i++) {
      layers.push(i % 6 === 0
        ? { attn: 'global', nq: 16, nkv: 2, h: 512, kvShared: true }
        : { attn: 'sliding', nq: 16, nkv: 8, h: 256, kvShared: false });
    }
    return { d: 2816, V: 262144, window: 1024, fD: 2112, E: 128, k: 8, fE: 704, fSC: 2112, selfCond: true, tied: true, layers };
  }

  // DSA-style sparse attention for the global layers: each query attends to `m` selected tokens in
  // blocks of `beta`, chosen by an indexer of `HI` heads of `hI` dims stored at `sI` bytes. `eta` is the
  // fraction of a canvas's queries whose selections are effectively independent (1: independent;
  // 1/b: every query selects the same blocks).
  const SPARSE = { m: 2048, beta: 64, eta: 1, HI: 8, hI: 128, sI: 1 };
  function sparsify(m, sp) {
    return { ...m, sparse: { ...SPARSE, ...(sp || {}) }, layers: m.layers.map((l) => (l.attn === 'global' ? { ...l, attn: 'sparse' } : l)) };
  }

  // Generic decoder: `pattern(i)` gives 'global' or 'sliding' for layer i (0-based).
  // Dense models have E = k = fE = 0 and their MLP in fD. TD twins of these models are
  // the same backbone with no self-conditioning.
  function makeModel(c) {
    const layers = [];
    for (let i = 0; i < c.L; i++) {
      const kind = c.pattern ? c.pattern(i) : 'global';
      layers.push({ attn: kind, nq: c.nq, nkv: c.nkv, h: c.h, kvShared: false });
    }
    return { d: c.d, V: c.V, window: c.window || Infinity, fD: c.fD || 0, E: c.E || 0, k: c.k || 0, fE: c.fE || 0,
      fSC: 0, selfCond: false, tied: !!c.tied, layers };
  }

  // Shapes from each model's config.json on Hugging Face.
  const MODELS = {
    dgemma: { label: 'DiffusionGemma 26B-A4B', group: 'MoE', build: gemma4_26b },
    dgemma_sparse: { label: 'DiffusionGemma, sparse global layers', group: 'MoE', build: () => sparsify(gemma4_26b()) },
    qwen3_30b: { label: 'Qwen3-30B-A3B', group: 'MoE', build: () => makeModel({ d: 2048, V: 151936, L: 48, nq: 32, nkv: 4, h: 128, E: 128, k: 8, fE: 768 }) },
    qwen3_235b: { label: 'Qwen3-235B-A22B', group: 'MoE', build: () => makeModel({ d: 4096, V: 151936, L: 94, nq: 64, nkv: 4, h: 128, E: 128, k: 8, fE: 1536 }) },
    gptoss_20b: { label: 'gpt-oss-20b', group: 'MoE', build: () => makeModel({ d: 2880, V: 201088, L: 24, nq: 64, nkv: 8, h: 64, E: 32, k: 4, fE: 2880, window: 128, pattern: (i) => (i % 2 === 0 ? 'sliding' : 'global') }) },
    gptoss_120b: { label: 'gpt-oss-120b', group: 'MoE', build: () => makeModel({ d: 2880, V: 201088, L: 36, nq: 64, nkv: 8, h: 64, E: 128, k: 4, fE: 2880, window: 128, pattern: (i) => (i % 2 === 0 ? 'sliding' : 'global') }) },
    mixtral: { label: 'Mixtral 8x7B', group: 'MoE', build: () => makeModel({ d: 4096, V: 32000, L: 32, nq: 32, nkv: 8, h: 128, E: 8, k: 2, fE: 14336 }) },
    qwen3_8b: { label: 'Qwen3-8B', group: 'Dense', build: () => makeModel({ d: 4096, V: 151936, L: 36, nq: 32, nkv: 8, h: 128, fD: 12288 }) },
    qwen3_32b: { label: 'Qwen3-32B', group: 'Dense', build: () => makeModel({ d: 5120, V: 151936, L: 64, nq: 64, nkv: 8, h: 128, fD: 25600 }) },
    llama31_8b: { label: 'Llama 3.1 8B', group: 'Dense', build: () => makeModel({ d: 4096, V: 128256, L: 32, nq: 32, nkv: 8, h: 128, fD: 14336 }) },
    llama33_70b: { label: 'Llama 3.3 70B', group: 'Dense', build: () => makeModel({ d: 8192, V: 128256, L: 80, nq: 64, nkv: 8, h: 128, fD: 28672 }) },
  };

  // ------------------------------------------------------------ shapes

  const kappa = (l) => (l.kvShared ? 1 : 2); // projected K/V tensors per layer
  // K/V tensors kept in the cache: 2 unless the layer has K = V and the cache stores it once.
  const cacheTensors = (l, o) => (l.kvShared && o.kvOnce ? 1 : 2);
  const attnParams = (m, l) => m.d * l.h * (2 * l.nq + kappa(l) * l.nkv) + (l.attn === 'sparse' ? 2 * m.d * m.sparse.HI * m.sparse.hI : 0);
  const denseParams = (m) => 3 * m.d * m.fD;
  const expertParams = (m) => 3 * m.d * m.fE;
  const routerParams = (m) => m.d * m.E;
  // 7 RMSNorm vectors + router scale (d each), per-expert scale (E), q/k norms (h each), layer scalar.
  const miscParams = (m, l) => 8 * m.d + m.E + 2 * l.h + 1;
  const scParams = (m) => 3 * m.d * m.fSC + m.d;

  // Expected number of distinct experts a layer touches when N tokens each pick a
  // uniformly random k-subset of the E experts.
  const distinctExperts = (m, N) => (m.E > 0 ? m.E * (1 - Math.pow(1 - m.k / m.E, N)) : 0);

  // Σ_{c=a}^{z} min(c, W) for integers a ≤ z (W may be Infinity).
  function sumMin(a, z, W) {
    if (z < a) return 0;
    if (z <= W) return ((a + z) * (z - a + 1)) / 2;
    if (a >= W) return (z - a + 1) * W;
    return ((a + W) * (W - a + 1)) / 2 + (z - W) * W;
  }

  // Number of earlier positions a query may see in layer l (Infinity for global).
  const reach = (m, l, o) => (l.attn === 'sliding' && o.honourWindow ? m.window - 1 : Infinity);

  // Σ over the n queries of one sequence of the number of keys each query attends to.
  function attendedKeys(m, l, C, n, mask, o) {
    const W = reach(m, l, o);
    return sumMin(C, C + n - 1, W) + n + (mask === 'bidir' ? sumMin(0, n - 1, W) : 0);
  }

  // Expected number of cached tokens that n queries of one sequence read in a sparse layer with
  // context C: each selects m of the C tokens (block-wise), and eta·n of the selections are independent.
  function sparseRead(m, C, n) {
    const { m: msel, eta } = m.sparse;
    if (C <= msel) return C;
    return C * (1 - Math.pow(1 - msel / C, Math.max(1, eta * n)));
  }
  // Keys each query scores in the sparse core: at most m of the ones it can see.
  function sparseKeys(m, C, n, mask) {
    const msel = m.sparse.m;
    return mask === 'bidir' ? n * Math.min(C + n, msel) : sumMin(C + 1, C + n, msel);
  }

  // Activation elements moved per token per layer under the reference kernel schedule.
  function actPerToken(m, l) {
    return 23 * m.d + l.h * (6 * l.nq + 4 * kappa(l) * l.nkv) + 2 * m.fD
      + m.k * (3 * m.d + 2 * m.fE) + m.E + 2 * m.k;
  }

  // ------------------------------------------------------------ one forward pass

  // p: { B, n, C, mask: 'causal'|'bidir', logits, softEmb, scMlp, kvWrite, lambda, depth }
  // depth scales every per-layer term (FLOPs, weights, KV traffic, activations): a decoder
  // with depth·L layers of the encoder's layer mix. Vocabulary and self-conditioning terms are not scaled.
  // o: { bw, bwOther, bkv, ba, bl, kvOnce, rkv, honourWindow }
  function pass(m, p, o) {
    const N = p.B * p.n;
    const U = distinctExperts(m, N);
    const r = { flin: 0, fatt: 0, fhead: 0, fsc: 0, qw: 0, qkvr: 0, qkvw: 0, qact: 0, qio: 0, U };
    // Kernel classes: dense linear layers, experts, global attention, windowed attention, vocabulary head.
    // Each class carries its own FLOPs and bytes, so a pass can be timed kernel by kernel.
    const cls = { dense: { F: 0, Q: 0 }, expert: { F: 0, Q: 0 }, attnG: { F: 0, Q: 0 }, attnW: { F: 0, Q: 0 }, attnS: { F: 0, Q: 0 }, index: { F: 0, Q: 0 }, head: { F: 0, Q: 0 } };
    // Linear-layer weights (attention, dense MLP, experts) may be FP8; the rest stays at bwOther.
    let wLin = 0, wDense = 0, wExpert = 0, wDenseOther = 0;
    const normW = p.logits > 0 ? m.d : 0; // final norm, only needed where logits are taken
    let kvR = 0, kvW = 0, act = 0;
    const kv = { attnG: { r: 0, w: 0 }, attnW: { r: 0, w: 0 }, attnS: { r: 0, w: 0 }, index: { r: 0, w: 0 } };
    for (const l of m.layers) {
      const fd = 2 * N * (attnParams(m, l) + denseParams(m) + routerParams(m)), fe = 2 * N * m.k * expertParams(m);
      r.flin += fd + fe; cls.dense.F += fd; cls.expert.F += fe;
      const sparse = l.attn === 'sparse';
      const fa = 4 * l.nq * l.h * p.B * (sparse ? sparseKeys(m, p.C, p.n, p.mask) : attendedKeys(m, l, p.C, p.n, p.mask, o));
      r.fatt += fa;
      if (sparse) {
        const fi = 2 * m.sparse.HI * m.sparse.hI * p.B * attendedKeys(m, l, p.C, p.n, p.mask, o);
        r.fatt += fi; cls.index.F += fi;
        const idxTok = m.sparse.HI * m.sparse.hI * (m.sparse.sI / o.bkv); // in KV-byte units, scaled below
        kv.index.r += p.B * p.C * idxTok; kv.index.w += p.B * p.kvWrite * idxTok;
      }
      wDense += attnParams(m, l) + denseParams(m);
      wExpert += U * expertParams(m);
      wDenseOther += routerParams(m) + miscParams(m, l);
      const cached = sparse ? sparseRead(m, p.C, p.n) : Math.min(p.C, reach(m, l, o));
      const perTok = cacheTensors(l, o) * l.nkv * l.h;
      kvR += p.B * cached * perTok;
      kvW += p.B * p.kvWrite * perTok;
      const c = sparse ? 'attnS' : l.attn === 'sliding' && o.honourWindow ? 'attnW' : 'attnG';
      cls[c].F += fa; kv[c].r += p.B * cached * perTok; kv[c].w += p.B * p.kvWrite * perTok;
      act += N * actPerToken(m, l);
    }
    const dep = p.depth ?? 1;
    r.flin *= dep; r.fatt *= dep; kvR *= dep; kvW *= dep; act *= dep;
    for (const c of ['attnG', 'attnW', 'attnS', 'index']) { kv[c].r *= dep; kv[c].w *= dep; }
    for (const c of ['dense', 'expert', 'attnG', 'attnW', 'attnS', 'index']) cls[c].F *= dep;
    kvR += kv.index.r; kvW += kv.index.w; // the index cache is counted with the KV traffic
    wDense *= dep; wExpert *= dep; wDenseOther *= dep;
    wLin = wDense + wExpert;
    let wOther = wDenseOther + normW;
    r.fhead = 2 * m.d * m.V * p.B * p.logits;
    const soft = p.softEmb && m.selfCond, scm = p.scMlp && m.selfCond;
    r.fsc = N * ((soft ? 2 * m.V * m.d : 0) + (scm ? 6 * m.d * m.fSC : 0));

    const embReads = (p.logits > 0 ? 1 : 0) + (soft ? 1 : 0);
    const wHead = embReads * m.V * m.d + (scm ? scParams(m) : 0);
    wOther += wHead;
    r.qw = wLin * o.bw + wOther * o.bwOther;
    r.qkvr = kvR * o.rkv * o.bkv;
    r.qkvw = kvW * o.bkv;
    const scAct = scm ? N * (8 * m.d + 2 * m.fSC) : 0;
    r.qact = (act + 2 * p.B * p.logits * m.d + scAct) * o.ba;
    const ioHead = p.B * p.logits * (m.d * o.ba + p.lambda * m.V * o.bl);
    r.qio = N * m.d * o.bwOther + ioHead;

    // Bytes by class. KV reads may be repeated (rkv); writes are not.
    for (const c of ['attnG', 'attnW', 'attnS', 'index']) cls[c].Q = kv[c].r * o.rkv * o.bkv + kv[c].w * o.bkv;
    cls.dense.Q = wDense * o.bw + (wDenseOther + normW) * o.bwOther + act * o.ba + N * m.d * o.bwOther;
    cls.expert.Q = wExpert * o.bw;
    cls.head.F = r.fhead + r.fsc;
    cls.head.Q = wHead * o.bwOther + (2 * p.B * p.logits * m.d + scAct) * o.ba + ioHead;
    r.cls = cls;

    r.F = r.flin + r.fatt + r.fhead + r.fsc;
    r.Q = r.qw + r.qkvr + r.qkvw + r.qact + r.qio;
    r.AI = r.F / r.Q;
    return r;
  }

  // ------------------------------------------------------------ pass schedules

  const passes = {
    arPrefill: (w) => ({ B: w.B, n: w.P, C: 0, mask: 'causal', logits: 1, softEmb: false, scMlp: false, kvWrite: w.P, lambda: w.lambdaAR }),
    arDecode: (w, C) => ({ B: w.B, n: 1, C, mask: 'causal', logits: 1, softEmb: false, scMlp: false, kvWrite: 1, lambda: w.lambdaAR }),
    tdPrefill: (w) => ({ B: w.B, n: w.P, C: 0, mask: 'causal', logits: 0, softEmb: false, scMlp: false, kvWrite: w.P, lambda: 0 }),
    tdDenoise: (w, C, j) => ({ B: w.B, n: w.b, C, mask: 'bidir', logits: w.b, softEmb: j > 0, scMlp: true, kvWrite: 0, lambda: w.lambdaTD, depth: w.r ?? 1 }),
    tdCommit: (w, C) => ({ B: w.B, n: w.b, C, mask: 'causal', logits: 0, softEmb: false, scMlp: false, kvWrite: w.b, lambda: 0 }),
  };

  // Roofline time of one pass; FP8 linear layers run at peakFp8.
  // hw.kernels = 'whole' (default) times the pass as one kernel, max(F/pi, Q/beta);
  // 'sum' times each kernel class on its own and adds them up.
  const CLASSES = ['dense', 'expert', 'attnG', 'attnW', 'attnS', 'index', 'head'];
  function passTime(r, hw) {
    const fFast = hw.fp8 ? r.flin : 0;
    const tc = fFast / hw.peakFp8 + (r.F - fFast) / hw.peak;
    const tm = r.Q / hw.bw;
    const tWhole = Math.max(tc, tm);
    const cls = {};
    let tSum = 0;
    for (const c of CLASSES) {
      const k = r.cls[c], peak = hw.fp8 && (c === 'dense' || c === 'expert') ? hw.peakFp8 : hw.peak;
      const ctc = k.F / peak, ctm = k.Q / hw.bw, t = Math.max(ctc, ctm);
      cls[c] = { t, tc: ctc, tm: ctm, bound: k.F > 0 || k.Q > 0 ? (ctc >= ctm ? 'compute' : 'memory') : 'none' };
      tSum += t;
    }
    const sum = hw.kernels === 'sum';
    // Under the sum rule a pass counts as compute-bound when every class that does work is.
    const allCompute = CLASSES.every((c) => cls[c].bound !== 'memory' || r.cls[c].F === 0 && r.cls[c].Q === 0);
    const ratio = sum ? Math.min(...CLASSES.filter((c) => r.cls[c].Q > 0 && r.cls[c].F > 0).map((c) => cls[c].tc / cls[c].tm)) : tc / tm;
    return { t: sum ? tSum : tWhole, tc, tm, tWhole, tSum, cls, compute: sum ? allCompute : tc >= tm, ratio };
  }

  function newTotal() { return { F: 0, Q: 0, t: 0, tc: 0, tm: 0, passes: 0, computeBoundTime: 0 }; }
  function add(T, r, hw) {
    const x = passTime(r, hw);
    T.F += r.F; T.Q += r.Q; T.t += x.t; T.tc += x.tc; T.tm += x.tm; T.passes += 1;
    if (x.compute) T.computeBoundTime += x.t;
  }

  // Whole generation: prefill of P tokens, then G generated tokens per sequence.
  function generate(m, w, o, hw) {
    const ar = { pre: newTotal(), dec: newTotal() };
    add(ar.pre, pass(m, passes.arPrefill(w), o), hw);
    for (let t = 1; t <= w.G - 1; t++) add(ar.dec, pass(m, passes.arDecode(w, w.P + t - 1), o), hw);

    const td = { pre: newTotal(), dec: newTotal(), firstCanvas: 0 };
    add(td.pre, pass(m, passes.tdPrefill(w), o), hw);
    const M = Math.ceil(w.G / w.b);
    for (let c = 0; c < M; c++) {
      const C = w.P + c * w.b;
      const before = td.dec.t;
      for (let j = 0; j < w.S; j++) add(td.dec, pass(m, passes.tdDenoise(w, C, j), o), hw);
      add(td.dec, pass(m, passes.tdCommit(w, C), o), hw);
      if (c === 0) td.firstCanvas = td.dec.t - before;
    }

    const tokens = w.B * w.G;
    const res = {
      ar: { ...ar, ttft: ar.pre.t, latency: ar.pre.t + ar.dec.t, thrDecode: (w.B * (w.G - 1)) / ar.dec.t, thrE2E: tokens / (ar.pre.t + ar.dec.t) },
      td: { ...td, ttft: td.pre.t + td.firstCanvas, latency: td.pre.t + td.dec.t, thrDecode: tokens / td.dec.t, thrE2E: tokens / (td.pre.t + td.dec.t) },
    };
    res.gainDecode = res.td.thrDecode / res.ar.thrDecode;
    res.gainE2E = res.td.thrE2E / res.ar.thrE2E;
    return res;
  }

  // KV-cache bytes held for one sequence of `len` positions (sliding layers keep one window).
  function kvBytesPerSeq(m, len, o) {
    let s = 0;
    for (const l of m.layers) {
      s += (l.attn === 'sliding' ? Math.min(len, m.window) : len) * cacheTensors(l, o) * l.nkv * l.h * o.bkv;
      if (l.attn === 'sparse') s += len * m.sparse.HI * m.sparse.hI * m.sparse.sI;
    }
    return s;
  }

  // HBM footprint: all weights, the batch's KV cache at full length, and one pass's logits.
  function footprint(m, w, o, mode) {
    let lin = 0, other = m.d + (m.tied ? 1 : 2) * m.V * m.d + (mode === 'td' && m.selfCond ? scParams(m) : 0);
    for (const l of m.layers) {
      lin += attnParams(m, l) + denseParams(m) + m.E * expertParams(m);
      other += routerParams(m) + miscParams(m, l);
    }
    const extra = mode === 'td' ? Math.max(0, (w.r ?? 1) - 1) : 0; // decoder layers beyond the encoder's
    let layerOther = 0;
    for (const l of m.layers) layerOther += routerParams(m) + miscParams(m, l);
    const weights = lin * (1 + extra) * o.bw + (other + extra * layerOther) * o.bwOther;
    const kv = w.B * kvBytesPerSeq(m, w.P + w.G, o);
    const logits = w.B * (mode === 'td' ? w.b : 1) * m.V * o.bl;
    return { weights, kv, logits, total: weights + kv + logits };
  }

  // ------------------------------------------------------------ steady state at fixed context

  // Exact gain at one context C: b·t_AR(C) over the time of one canvas at C.
  function steady(m, w, o, hw, C) {
    const arPass = pass(m, passes.arDecode(w, C), o);
    const ar = passTime(arPass, hw);
    const d1 = passTime(pass(m, passes.tdDenoise(w, C, 1), o), hw);
    const d0 = passTime(pass(m, passes.tdDenoise(w, C, 0), o), hw);
    const cm = passTime(pass(m, passes.tdCommit(w, C), o), hw);
    const canvas = d0.t + (w.S - 1) * d1.t + cm.t;
    const kv = arPass.qkvr + arPass.qkvw;
    return {
      gain: (w.b * ar.t) / canvas,
      arCompute: ar.compute, tdCompute: d1.compute,
      arKV: kv > arPass.qw,
      arKVshare: kv / (kv + arPass.qw), // KV reads as a share of an AR step's weight + KV bytes
      tdRatio: d1.ratio,                // > 1: a denoise pass is compute-bound (every class, under the sum rule)
      ar, d1, cm,                       // per-pass timings, with per-class detail
    };
  }

  // ------------------------------------------------------------ compact per-token model (§4–§9)

  // Costs per generated token (batch-amortised): FLOPs f, bytes q. TD costs are per committed token.
  function compact(m, w, o, hw) {
    const L = m.layers.length, Vd = m.V * m.d, We = expertParams(m), r = isFinite(m.window) ? m.window - 1 : 0;
    let Nact = 0, lin = 0, other = m.d, aG = 0, aS = 0, nuG = 0, nuS = 0, sumA = 0, aSp = 0, nuSp = 0, aI = 0, nuI = 0;
    for (const l of m.layers) {
      Nact += attnParams(m, l) + denseParams(m) + routerParams(m) + m.k * We;
      lin += attnParams(m, l) + denseParams(m);
      other += routerParams(m) + miscParams(m, l);
      const a = 4 * l.nq * l.h, nu = o.bkv * cacheTensors(l, o) * l.nkv * l.h * o.rkv;
      if (l.attn === 'sparse') { aSp += a; nuSp += nu; aI += 2 * m.sparse.HI * m.sparse.hI; nuI += m.sparse.HI * m.sparse.hI * m.sparse.sI * o.rkv; }
      else if (l.attn === 'sliding' && o.honourWindow) { aS += a; nuS += nu; } else { aG += a; nuG += nu; }
      sumA += actPerToken(m, l);
    }
    const sp = m.sparse || SPARSE, msel = sp.m;
    // Union of the selections of n queries, in tokens (Definition 4).
    const unionRead = (C, n) => (C <= msel ? C : C * (1 - Math.pow(1 - msel / C, Math.max(1, sp.eta * n))));
    const S = w.S, rd = w.r ?? 1, om = S * rd + 1, TPF = w.b / om, Istar = hw.peak / hw.bw;
    const phi = (C) => 2 * Nact + aG * C + aS * Math.min(C, r) + aSp * Math.min(C, msel) + aI * C;
    const qkv = (C) => nuG * C + nuS * Math.min(C, r) + nuSp * Math.min(C, msel) + nuI * C;       // an AR step
    const qkvTD = (C) => nuG * C + nuS * Math.min(C, r) + nuSp * unionRead(C, w.b) + nuI * C;    // a TD pass
    const wBytes = (U, e, sc) => o.bw * (lin + L * U * We) + o.bwOther * (other + e * Vd + (sc ? scParams(m) : 0));
    const WAR = (B) => wBytes(distinctExperts(m, B), 1, false);
    const WTD = (B) => wBytes(distinctExperts(m, B * w.b), m.selfCond ? 2 : 1, m.selfCond);
    const Wtot = wBytes(m.E, 1, false);
    const muAR = o.ba * (sumA + 3 * m.d) + o.bwOther * m.d + w.lambdaAR * m.V * o.bl;
    const muTD = om * o.ba * sumA + (S + 1) * o.bwOther * m.d + S * (o.ba * (3 * m.d + (m.selfCond ? 8 * m.d + 2 * m.fSC : 0)) + w.lambdaTD * m.V * o.bl);
    const fAR = (C) => phi(C) + 2 * Vd;
    const fTD = (C) => om * phi(C) + 2 * (m.selfCond ? 2 * S - 1 : S) * Vd + (m.selfCond ? 6 * m.d * m.fSC * S : 0);
    const qAR = (B, C) => WAR(B) / B + qkv(C) + muAR;
    const qTD = (B, C) => (WTD(B) / B + qkvTD(C)) / TPF + muTD;
    const cost = (f, q) => Math.max(f / hw.peak, q / hw.bw);
    const gain = (B, C) => cost(fAR(C), qAR(B, C)) / cost(fTD(C), qTD(B, C));
    const Pi = (B) => WTD(B) / WAR(B);
    const CF = aG > 0 ? (2 * Nact) / aG : Infinity;
    const Ikv = nuG > 0 ? aG / nuG : aS / nuS;
    // Batch at which TD passes turn compute-bound (TD weights are saturated: B·b ≫ E/k).
    const BTD = (C) => { const den = TPF * (fTD(C) / Istar - muTD) - qkvTD(C); return den > 0 ? WTD(1) / den : Infinity; };
    // Parity batch with AR memory-bound on saturated weights and TD compute-bound.
    const Bx = (C) => { const den = fTD(C) / Istar - qkv(C) - muAR; return den > 0 ? Wtot / den : Infinity; };
    // Context at which an AR step reads as many KV bytes as weight bytes.
    const CQ = (B) => Math.max(0, (WAR(B) / B - nuS * r) / nuG);
    // Context beyond which TD wins at every batch size (needs I* > (S+1)·I_kv).
    const den = Istar * nuG - om * aG;
    const Cx = den > 0 ? (om * (2 * Nact + aS * r) + 2 * (m.selfCond ? 2 * S - 1 : S) * Vd + (m.selfCond ? 6 * m.d * m.fSC * S : 0) - Istar * (nuS * r + muAR)) / den : Infinity;
    return { om, Nact, Vd, aG, aS, nuG, nuS, aSp, nuSp, aI, nuI, msel, sp, unionRead, r, TPF, Istar, phi, qkv, qkvTD, WAR, WTD, Wtot, muAR, muTD, fAR, fTD, qAR, qTD, gain, Pi, CF, Ikv, BTD, Bx, CQ, Cx };
  }

  // Per-kernel-class version of the compact model, for Proposition S1: FLOPs per position and
  // bytes per pass by class, the per-class intensities, and the harmonic-mean gain.
  function split(m, w, o, hw) {
    const L = m.layers.length, We = expertParams(m), r = isFinite(m.window) ? m.window - 1 : 0;
    let Nd = 0, wD = 0, wDo = m.d, aG = 0, aS = 0, nuG = 0, nuS = 0, aSp = 0, nuSp = 0, aI = 0, nuI = 0;
    for (const l of m.layers) {
      Nd += attnParams(m, l) + denseParams(m) + routerParams(m);
      wD += attnParams(m, l) + denseParams(m);
      wDo += routerParams(m) + miscParams(m, l);
      const a = 4 * l.nq * l.h, nu = o.bkv * cacheTensors(l, o) * l.nkv * l.h * o.rkv;
      if (l.attn === 'sparse') { aSp += a; nuSp += nu; aI += 2 * m.sparse.HI * m.sparse.hI; nuI += m.sparse.HI * m.sparse.hI * m.sparse.sI * o.rkv; }
      else if (l.attn === 'sliding' && o.honourWindow) { aS += a; nuS += nu; } else { aG += a; nuG += nu; }
    }
    const sp = m.sparse || SPARSE, msel = sp.m;
    const unionRead = (C, n) => (C <= msel ? C : C * (1 - Math.pow(1 - msel / C, Math.max(1, sp.eta * n))));
    const S = w.S, rd = w.r ?? 1, om = S * rd + 1, Istar = hw.peak / hw.bw, b = w.b;
    const Wdense = wD * o.bw + wDo * o.bwOther;                 // bytes, shared by the batch
    const Wexp = (N) => L * distinctExperts(m, N) * We * o.bw; // bytes, shared by the batch
    // Per class: FLOPs per position phi, shared bytes per pass W(B), per-sequence bytes q(C).
    const classes = {
      dense: { phi: () => 2 * Nd, W: () => Wdense, q: () => 0 },
      expert: { phi: () => 2 * L * m.k * We, WAR: (B) => Wexp(B), WTD: (B) => Wexp(B * b), q: () => 0 },
      attnG: { phi: (C) => aG * C, W: () => 0, q: (C) => nuG * C },
      attnW: { phi: (C) => aS * Math.min(C, r), W: () => 0, q: (C) => nuS * Math.min(C, r) },
      attnS: { phi: (C) => aSp * Math.min(C, msel), W: () => 0, q: (C) => nuSp * Math.min(C, msel), qTD: (C) => nuSp * unionRead(C, b) },
      index: { phi: (C) => aI * C, W: () => 0, q: (C) => nuI * C },
    };
    const Wof = (c, B, td) => (c.WAR ? (td ? c.WTD(B) : c.WAR(B)) : c.W());
    const IAR = (k, B, C) => { const c = classes[k]; const q = Wof(c, B, false) / B + c.q(C); return q > 0 ? c.phi(C) / q : Infinity; };
    const ITD = (k, B, C) => { const c = classes[k]; const q = Wof(c, B, true) / B + (c.qTD ? c.qTD(C) : c.q(C)); return q > 0 ? (b * c.phi(C)) / q : Infinity; };
    // Time per token in units of 1/beta: sum over classes of phi / min(I, I*).
    const tAR = (B, C) => Object.keys(classes).reduce((t, k) => t + classes[k].phi(C) / Math.min(IAR(k, B, C), Istar), 0);
    const tTD = (B, C) => om * Object.keys(classes).reduce((t, k) => t + classes[k].phi(C) / Math.min(ITD(k, B, C), Istar), 0);
    const gain = (B, C) => tAR(B, C) / tTD(B, C);
    // Whole-pass version of the same quantities (Proposition 1).
    const phi = (C) => Object.keys(classes).reduce((t, k) => t + classes[k].phi(C), 0);
    const qAR = (B, C) => Object.keys(classes).reduce((t, k) => t + Wof(classes[k], B, false) / B + classes[k].q(C), 0);
    const qTD = (B, C) => Object.keys(classes).reduce((t, k) => t + Wof(classes[k], B, true) / B + (classes[k].qTD ? classes[k].qTD(C) : classes[k].q(C)), 0);
    const gainWhole = (B, C) => Math.min((b * phi(C)) / qTD(B, C), Istar) / (om * Math.min(phi(C) / qAR(B, C), Istar));
    // Share of AR's time in each class, and per-class speed ratio g.
    const shares = (B, C) => { const tot = tAR(B, C); const out = {}; for (const k of Object.keys(classes)) out[k] = classes[k].phi(C) / Math.min(IAR(k, B, C), Istar) / tot; return out; };
    const g = (k, B, C) => Math.min(ITD(k, B, C), Istar) / Math.min(IAR(k, B, C), Istar);
    return { classes, Nd, Wdense, Wexp, aG, aS, nuG, nuS, r, om, Istar, b, IAR, ITD, tAR, tTD, gain, gainWhole, shares, g, phi, qAR, qTD };
  }

  function paramCounts(m) {
    let total = (m.tied ? 1 : 2) * m.V * m.d, active = 0;
    for (const l of m.layers) {
      const ne = attnParams(m, l) + denseParams(m) + routerParams(m);
      total += ne + m.E * expertParams(m) + miscParams(m, l);
      active += ne + m.k * expertParams(m);
    }
    return { total, active, head: m.V * m.d };
  }

  root.BDModel = {
    MODELS, makeModel, paramCounts, sparsify, SPARSE,
    kvBytesPerSeq, footprint, steady, compact, split, CLASSES,
    gemma4_26b, attnParams, denseParams, expertParams, routerParams, miscParams, scParams,
    distinctExperts, sumMin, attendedKeys, actPerToken, pass, passes, passTime, generate, kappa,
  };
})(typeof window !== 'undefined' ? window : globalThis);
module.exports = globalThis.BDModel;
