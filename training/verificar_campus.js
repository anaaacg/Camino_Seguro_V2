// Verifica en Node (mismo app/libs/tf.min.js) que los 5 modelos exportados reproducen a Keras, y que el envoltorio de index.html
// (promedio del ensemble sobre la imagen con letterbox) da el mismo resultado que el promedio en Python. Uso: node training/verificar_final.js
const fs = require("fs"), path = require("path");
const ROOT = path.resolve(__dirname, ".."); const tf = require(path.join(ROOT, "app/libs/tf.min.js"));
const html = fs.readFileSync(path.join(ROOT, "app/index.html"), "utf8").replace(/\r\n/g, "\n");
const f32 = f => { const b = fs.readFileSync(f); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
(async () => {
  await tf.setBackend("cpu");
  const nombres = JSON.parse(html.match(/const MODELOS_ENS = (\[[^\]]*\])/)[1]);
  const redes = {};
  for (const n of nombres) {
    const d = path.join(ROOT, "app/modelo_web/campus", n); const mj = JSON.parse(fs.readFileSync(path.join(d, "model.json")));
    const b = fs.readFileSync(path.join(d, "group1-shard1of1.bin"));
    redes[n] = await tf.loadLayersModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest[0].weights, weightData: b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }));
  }
  const X = f32(path.join(ROOT, "results/verificacion_tfjs/campus_in.bin")), Y = f32(path.join(ROOT, "results/verificacion_tfjs/campus_out.bin"));
  const n = X.length / (128 * 128 * 3); let dmax = 0, igual = 0;
  const src = html.match(/const promedio[\s\S]*?modelo = \{[\s\S]*?\n            \};/)[0];
  const modelo = new Function("tf", "redes", "MODELOS_ENS", "let modelo; " + src + "; return modelo;")(tf, redes, nombres);
  for (let k = 0; k < nombres.length; k++) {   // cada red contra Keras
    const P = await redes[nombres[k]].predict(tf.tensor4d(X, [n, 128, 128, 3])).data();
    for (let i = 0; i < n * 6; i++) dmax = Math.max(dmax, Math.abs(P[i] - Y[k * n * 6 + i]));
  }
  for (let i = 0; i < n; i++) {   // envoltorio de la app contra promedio de Keras
    const x = tf.tensor4d(X.slice(i * 49152, (i + 1) * 49152), [1, 128, 128, 3]);
    const p = Array.from(await modelo.predict({ estirada: x, pad: x }).data());
    const r = new Array(6).fill(0); for (let k = 0; k < nombres.length; k++) for (let c = 0; c < 6; c++) r[c] += Y[k * n * 6 + i * 6 + c] / nombres.length;
    dmax = Math.max(dmax, Math.max(...p.map((v, c) => Math.abs(v - r[c]))));
    if (p.indexOf(Math.max(...p)) === r.indexOf(Math.max(...r))) igual++;
  }
  console.log(`modelos=${nombres.length} imagenes=${n} dif.max=${dmax.toExponential(2)} ensemble misma clase=${igual}/${n}`);
  console.log(dmax < 1e-3 && igual === n ? "VERIFICACION OK" : "VERIFICACION FALLIDA");
})().catch(e => { console.error("ERROR", e.message); process.exit(2); });
