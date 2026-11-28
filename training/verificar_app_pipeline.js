// Ejecuta el codigo REAL de index.html (conBarras + envoltorio del ensemble) en Node con el mismo tf.min.js.
const fs = require("fs"), path = require("path");
const ROOT = path.resolve(__dirname, ".."); const tf = require(path.join(ROOT, "app/libs/tf.min.js"));
const html = fs.readFileSync(path.join(ROOT, "app/index.html"), "utf8").replace(/\r\n/g, "\n");
const conBarras = new Function("tf", html.match(/function conBarras\(imagen\) \{[\s\S]*?\n    \}\n/)[0] + "; return conBarras;")(tf);
(async () => {
  await tf.setBackend("cpu");
  const redes = {};
  for (const n of ["e6", "e11", "e12"]) {
    const d = path.join(ROOT, "app/modelo_web/ens", n); const mj = JSON.parse(fs.readFileSync(path.join(d, "model.json")));
    const b = fs.readFileSync(path.join(d, "group1-shard1of1.bin"));
    redes[n] = await tf.loadLayersModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest[0].weights, weightData: b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }));
  }
  // el envoltorio se extrae tal cual de index.html
  const src = html.match(/modelo = \{\n\s+outputs:[\s\S]*?\n            \};/)[0];
  const modelo = new Function("tf", "redes", "MODELOS_ENS", "let modelo; " + src + "; return modelo;")(tf, redes, ["e6", "e11", "e12"]);
  const meta = JSON.parse(fs.readFileSync(path.join(ROOT, "results/verificacion_tfjs/app_meta.json")));
  const raw = fs.readFileSync(path.join(ROOT, "results/verificacion_tfjs/app_in.bin"));
  const rf = fs.readFileSync(path.join(ROOT, "results/verificacion_tfjs/app_ref.bin"));
  const ref = new Float32Array(rf.buffer.slice(rf.byteOffset, rf.byteOffset + rf.byteLength));
  let off = 0, igual = 0, maxd = 0, sumd = 0; const t0 = Date.now();
  for (let i = 0; i < meta.length; i++) {
    const [h, w, c] = meta[i]; const n = h * w * c;
    const img = tf.tensor3d(Float32Array.from(raw.subarray(off, off + n)), [h, w, 3]); off += n;
    const out = tf.tidy(() => {
      const est = tf.image.resizeBilinear(img, [128, 128], false, true).div(255).expandDims(0);
      return modelo.predict({ estirada: est, pad: conBarras(img) });
    });
    const p = Array.from(await out.data()); const r = Array.from(ref.slice(i * 6, i * 6 + 6));
    if (p.indexOf(Math.max(...p)) === r.indexOf(Math.max(...r))) igual++;
    const d = Math.max(...p.map((v, k) => Math.abs(v - r[k]))); maxd = Math.max(maxd, d); sumd += d;
    img.dispose(); out.dispose();
  }
  console.log(`imagenes=${meta.length} misma clase=${igual}/${meta.length} dif.max prob=${maxd.toFixed(3)} dif.media=${(sumd / meta.length).toFixed(3)} (CPU Node: ${((Date.now() - t0) / meta.length).toFixed(0)} ms/img)`);
})().catch(e => { console.error("ERROR", e.message); process.exit(2); });
