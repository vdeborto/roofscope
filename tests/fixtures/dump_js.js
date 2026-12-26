// Reference numbers of the book's calculator for tests/core/test_costmodel_js.py:
//   node dump_js.js > js_reference.json
const M = require('./bdmodel.js');
const hw = { peak: 989e12, peakFp8: 1978e12, bw: 4.8e12, mem: 141e9, fp8: false };
const o = { bw: 2, bwOther: 2, bkv: 2, ba: 0, bl: 2, kvOnce: false, rkv: 1, honourWindow: true };
const out = [];
for (const sparse of [false, true])
for (const fp8 of [false, true]) for (const B of [1, 5, 64, 300]) for (const C of [1024, 5120, 65536, 1048576]) {
  const h = { ...hw, fp8 }, oo = { ...o, bw: fp8 ? 1 : 2 };
  const w = { B, P: 1024, G: 8192, b: 256, S: 14, r: 1, lambdaAR: 2, lambdaTD: 5 };
  const m = sparse ? M.sparsify(M.gemma4_26b()) : M.gemma4_26b();
  const s = M.steady(m, w, oo, h, C);
  const ar = M.pass(m, M.passes.arDecode(w, C), oo), d1 = M.pass(m, M.passes.tdDenoise(w, C, 1), oo);
  const cls = (r) => Object.fromEntries(M.CLASSES.map((c) => [c, r.cls[c]]));
  out.push({ sparse, fp8, B, C, gain: s.gain, arT: s.ar.t, arTSum: s.ar.tSum, d1T: s.d1.t, cmT: s.cm.t, arF: ar.F, arQ: ar.Q, d1F: d1.F, d1Q: d1.Q, arCls: cls(ar), d1Cls: cls(d1) });
}
console.log(JSON.stringify(out));
