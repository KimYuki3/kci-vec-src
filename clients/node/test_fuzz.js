// Random indexes, nothing specified (the Node client): new KciVec(dim, { metric }) + build() + search(q, k[, filter])
// must give the exact top k (rows with the same score may swap). As clients/python/test_fuzz_defaults.py: each index
// draws its metric, size (30 - 15,000 rows, both sides of 4,096), dims, data (long-tailed lengths, many identical rows,
// a small integer grid, a tight cluster, scaled by 1e-3 - 1e3, rank 2), dedup, and may insert rows, delete rows,
// update (delete + insert the same id), insert on a live id (replaces), addMany after build (then build()), compact(),
// save / load (with or without a key), and search with an array or a Set as the filter, or through searchAsync.
// delete of an id that is not there must answer false, of a live id true.
// Checked first: 200 indexes (seeds 3 - 7), 2,453 searches, 0 wrong.
// usage: node test_fuzz.js [seed] [indexes]   (KCI_VEC_NODE=<path of index.js> to check another build)
const fs = require('fs'), os = require('os'), path = require('path');
const { KciVec } = require(process.env.KCI_VEC_NODE || './index.js');
const seed0 = +(process.argv[2] || 3), runs = +(process.argv[3] || 40);
function mkrng(seed) {                      // mulberry32
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const g = () => { const x = u() || 1e-12, y = u(); return Math.sqrt(-2 * Math.log(x)) * Math.cos(2 * Math.PI * y); };
  const int = (lo, hi) => lo + Math.floor(u() * (hi - lo));
  const choice = (a) => a[Math.floor(u() * a.length)];
  const sample = (a, m) => { const b = a.slice(); for (let i = 0; i < Math.min(m, b.length); i++) { const j = i + Math.floor(u() * (b.length - i)); [b[i], b[j]] = [b[j], b[i]]; } return b.slice(0, Math.min(m, b.length)); };
  return { u, g, int, choice, sample };
}
function data(R, kind, n, d) {
  const X = [];
  const base = kind === 'tight' ? Array.from({ length: d }, R.g) : null;
  const lr = kind === 'lowrank' ? [Array.from({ length: d }, R.g), Array.from({ length: d }, R.g)] : null;
  const sc = kind === 'scale' ? 10 ** R.int(-3, 4) : 1;
  for (let i = 0; i < n; i++) {
    let x = Float64Array.from({ length: d }, R.g);
    if (kind === 'longtail') { const f = Math.exp(R.g()); x = x.map((v) => v * f); }
    else if (kind === 'grid') x = x.map(() => R.int(-2, 3));
    else if (kind === 'tight') x = x.map((v, j) => base[j] + 1e-3 * v);
    else if (kind === 'scale') x = x.map((v) => v * sc);
    else if (kind === 'lowrank') { const a = R.g(), b = R.g(); x = x.map((_, j) => a * lr[0][j] + b * lr[1][j]); }
    X.push(Float32Array.from(x));
  }
  if (kind === 'dups') { const m = Math.max(1, Math.floor(n / 20)); return X.map(() => X[R.int(0, m)]); }
  return X;
}
const dot = (a, b) => { let t = 0; for (let j = 0; j < a.length; j++) t += a[j] * b[j]; return t; };
function score(metric, x, q) {
  if (metric === 'cosine') return dot(x, q) / (Math.sqrt(dot(x, x)) * Math.sqrt(dot(q, q)) + 1e-300);
  if (metric === 'l2') { let t = 0; for (let j = 0; j < x.length; j++) t += (x[j] - q[j]) ** 2; return -t; }
  return dot(x, q);
}
const norm = (x) => Math.sqrt(dot(x, x));
const fixZero = (Y) => Y.map((y) => (y.some((v) => v !== 0) ? y : y.map((v) => v + 1)));
const scaleTo = (Y, top) => { const m = Math.max(...Y.map(norm), 1e-30); return Y.map((y) => y.map((v) => v * 0.9 * top / m)); };

(async () => {
  let bad = 0, total = 0; const log = [];
  const seen = {};
  for (let run = 0; run < runs; run++) {
    const seed = seed0 * 100000 + run, R = mkrng(seed), Rd = mkrng(seed + 1);
    const metric = R.choice(['cosine', 'l2', 'ip']), n = R.choice([30, 500, 4095, 4096, 6000, 15000]), d = R.choice([2, 7, 32, 96]);
    const kind = R.choice(['gauss', 'longtail', 'dups', 'grid', 'tight', 'scale', 'lowrank']);
    let X = data(R, kind, n, d); if (metric === 'cosine') X = fixZero(X);
    const top = Math.max(...X.map(norm));
    const ids = Array.from({ length: n }, (_, i) => i * 3 + 7);
    const dedup = R.u() < 0.2;
    let ix = new KciVec(d, { metric, dedup });
    const flat = new Float32Array(n * d); X.forEach((x, i) => flat.set(x, i * d));
    ix.addMany(ids, flat); ix.build();
    const ops = dedup ? ['dedup'] : []; const live = new Map(ids.map((id, i) => [id, X[i]]));
    const scaled = (m) => { let Y = data(R, kind, m, d); if (metric !== 'cosine') Y = scaleTo(Y, top); else Y = fixZero(Y); return Y; };
    const tryIns = (id, y) => { try { ix.insert(id, y); live.set(id, y); return 1; } catch (e) { return 0; } };
    if (R.u() < 0.4) { const m = R.choice([1, 10, 200]); const Y = scaled(m); let ok = 0; for (let j = 0; j < m; j++) ok += tryIns(1e9 + j, Y[j]); ops.push(`insert ${ok}/${m}`); }
    if (R.u() < 0.4) { for (const i of R.sample([...live.keys()], Math.min(Math.floor(live.size / 3), R.choice([1, 20, 1000])))) if (ix.delete(i)) live.delete(i); ops.push(`delete -> ${live.size}`); }
    if (R.u() < 0.3) { const Y = scaled(20); let up = 0; R.sample([...live.keys()], 20).forEach((i, j) => { if (ix.delete(i)) { live.delete(i); up += tryIns(i, Y[j]); } }); ops.push(`update ${up}`); }
    if (R.u() < 0.3 && live.size) { const Y = scaled(20); let rp = 0; R.sample([...live.keys()], 20).forEach((i, j) => { rp += tryIns(i, Y[j]); }); ops.push(`replace ${rp}`); }
    if (R.u() < 0.3) {                      // addMany after build: new, live and deleted ids, one id twice; then build()
      const m = R.choice([1, 10, 200]); const Y = scaled(m + 1);
      const gone = ids.filter((i) => !live.has(i));
      const pool = [...Array.from({ length: m }, (_, j) => 1e9 + 500 + j), ...R.sample([...live.keys()], Math.floor(m / 3) + 1), ...R.sample(gone, Math.floor(m / 3))];
      const aid = R.sample(pool, m); aid.push(aid[R.int(0, m)]);
      const fl = new Float32Array((m + 1) * d); Y.forEach((y, j) => fl.set(y, j * d));
      try { ix.addMany(aid, fl); aid.forEach((i, j) => live.set(i, Y[j])); ix.build(); ops.push(`add after build ${m + 1}`); }
      catch (e) { ops.push('add after build refused: ' + e.message.slice(0, 60)); ix.close(); continue; }
    }
    if (R.u() < 0.25 && live.size > 1) { ix.compact(); ops.push('compact'); }
    const goneNow = ids.slice(0, 2000).filter((i) => !live.has(i));
    for (const i of [...Rd.sample(goneNow, 3), 8]) { total++; if (ix.delete(i)) { bad++; log.push(`seed ${seed} ${metric} ${ops}: delete(${i}) of an id not there answered true`); } }
    if (live.size && Rd.u() < 0.5) { const i = [...live.keys()].sort((a, b) => a - b)[Rd.int(0, Math.min(50, live.size))]; total++; if (!ix.delete(i)) { bad++; log.push(`seed ${seed}: delete(${i}) of a live id answered false`); } else live.delete(i); }
    if (R.u() < 0.3) {
      const p = path.join(os.tmpdir(), `fzn_${process.pid}.kv`), key = R.u() < 0.5 ? 'fz-key' : undefined;
      ix.save(p, key); ix.close();
      try { ix = KciVec.load(p, key); } catch (e) { total++; bad++; log.push(`seed ${seed} ${metric} ${ops}: save then load failed: ${e.message}`); continue; }
      fs.unlinkSync(p); ops.push('save/load' + (key ? ' key' : ''));
    }
    const lid = [...live.keys()], LX = lid.map((i) => live.get(i));
    let filt = null, fdesc = '';
    if (R.u() < 0.4) { const share = R.choice([0.5, 0.05, 0.002]); const allow = lid.filter(() => R.u() < share); if (R.u() < 0.5) { filt = new Set(allow); fdesc = `Set ${share}`; } else { filt = allow; fdesc = `array ${share}`; } }
    if (!lid.length) { total++; const q = data(R, kind, 1, d)[0].map((v) => v + (metric === 'cosine' ? 1 : 0)); if (ix.search(q, 10).length) { bad++; log.push(`seed ${seed}: rows when none is left`); } ix.close(); continue; }
    const fset = filt === null ? null : new Set(filt);
    for (let qi = 0; qi < 10; qi++) {
      const k = R.choice([1, 10, 50, lid.length + 3]);
      let q = R.u() < 0.3 ? Float32Array.from(LX[R.int(0, LX.length)]) : data(R, kind, 1, d)[0];
      if (metric === 'cosine' && !q.some((v) => v !== 0)) q = q.map((v) => v + 1);
      const opt = filt === null ? {} : { filter: filt };
      const res = qi % 3 === 2 ? await ix.searchAsync(q, k, opt) : ix.search(q, k, opt);
      const S = [], aid = [];
      lid.forEach((i, j) => { if (!fset || fset.has(i)) { S.push(score(metric, LX[j], q)); aid.push(i); } });
      const want = Math.min(k, aid.length); total++; const why = [];
      if (res.length !== want) why.push(`count ${res.length} want ${want}`);
      const pos = new Map(aid.map((i, j) => [i, j])); const got = res.map((h) => h.id);
      if (got.some((i) => !pos.has(i))) why.push('id not allowed / not live');
      else if (want) {
        const srt = S.slice().sort((a, b) => b - a), kth = srt[want - 1], mx = Math.max(...S.map(Math.abs));
        const tol = 1e-5 * (Math.abs(kth) + mx * 0.1 + 1e-30), gs = got.map((i) => S[pos.get(i)]);
        if (new Set(got).size !== got.length) why.push('duplicate ids');
        const low = gs.filter((s) => s < kth - tol); if (low.length) why.push(`miss: ${low.length} rows below the ${want}-th (by up to ${Math.max(...low.map((s) => kth - s)).toPrecision(3)})`);
        for (let j = 1; j < gs.length; j++) if (gs[j] - gs[j - 1] > tol) { why.push('order'); break; }
      }
      if (why.length) { bad++; log.push(`seed ${seed} ${metric} n ${n} d ${d} ${kind} ${ops} ${fdesc} k ${k}${qi % 3 === 2 ? ' async' : ''}: ${why.join('; ')}`); }
    }
    for (const o of ops) { const w = o.split(/[ :]/)[0] + (o.startsWith('add after build refused') ? ' refused' : ''); seen[w] = (seen[w] || 0) + 1; }
    if (fdesc) { const w = 'filter ' + fdesc.split(' ')[0]; seen[w] = (seen[w] || 0) + 1; }
    ix.close();
  }
  console.log('operations: ' + JSON.stringify(seen));
  console.log(`checked ${total} searches in ${runs} indexes, ${bad} wrong`);
  for (const l of log.slice(0, 60)) console.log('  ' + l);
  console.log(bad ? 'FAILED' : 'ALL OK');
  process.exit(bad ? 1 : 0);
})();
