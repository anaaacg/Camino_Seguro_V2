"""Confident Learning simple sobre probabilidades FUERA DE MUESTRA (modelos entrenados solo con train, evaluados en
validation / validation_nueva). Genera una galeria HTML para revision manual rapida. NO elimina ni mueve nada.
Uso: python auditoria_07_etiquetas_dudosas.py   (lee results/experimento_14/<TAG>/prob_*.npy)"""
import numpy as np, base64, io, os
from pathlib import Path
from cs_lib import *
import cv2

TAGS = os.environ.get("TAGS", "a_base").split(",")
rows = cargar_meta()
y = np.array([int(r["label"]) for r in rows])
sp = np.array([r["split"] for r in rows])
P = np.zeros((len(rows), 6))
tiene = np.zeros(len(rows), bool)
for tag in TAGS:
    for s in ["validation", "validation_nueva"]:
        f = ROOT / "results/experimento_14" / tag / f"prob_{s}.npy"
        if f.exists():
            P[sp == s] += np.load(f)
            tiene |= sp == s
P[tiene] /= len(TAGS)
# umbral por clase = confianza media de la clase en sus propios ejemplos (Northcutt et al.)
t = np.array([P[tiene & (y == c), c].mean() for c in range(6)])
sospechosos = []
for i in np.where(tiene)[0]:
    cand = [c for c in range(6) if P[i, c] >= t[c]]
    if cand:
        c = max(cand, key=lambda k: P[i, k])
        if c != y[i]:
            sospechosos.append((P[i, c] - P[i, y[i]], i, c))
sospechosos.sort(reverse=True)
print("umbrales", t.round(2), "sospechosos", len(sospechosos), "de", tiene.sum())
mat = np.zeros((6, 6), int)
for _, i, c in sospechosos:
    mat[y[i], c] += 1
print("filas=etiqueta actual, columnas=clase sugerida\n", mat)

html = ["<html><meta charset=utf-8><body style='font-family:sans-serif;background:#111;color:#eee'><h2>Etiquetas dudosas (revisar manualmente)</h2>",
        "<p>Cada tarjeta: etiqueta actual -> sugerida por el modelo. Archivo en title. Ordenado por desacuerdo.</p>"]
for score, i, c in sospechosos[:300]:
    im = cv2.imread(str(ROOT / rows[i]["path"]))
    im = cv2.resize(im, (200, 200))
    b64 = base64.b64encode(cv2.imencode(".jpg", im)[1]).decode()
    html.append(f"<div style='display:inline-block;margin:4px;width:200px;font-size:12px' title='{rows[i]['path']}'>"
                f"<img src='data:image/jpeg;base64,{b64}'><br><b>{CLASSES[y[i]]}</b> &rarr; {CLASSES[c]} ({P[i,c]:.2f})<br>{rows[i]['split']} {rows[i]['file']}</div>")
html.append("</body></html>")
(ROOT / "results/auditoria/etiquetas_dudosas.html").write_text("\n".join(html), encoding="utf-8")
with open(ROOT / "results/auditoria/etiquetas_dudosas.csv", "w", encoding="utf-8") as f:
    f.write("path,etiqueta_actual,sugerida,prob_sugerida\n")
    for score, i, c in sospechosos:
        f.write(f"{rows[i]['path']},{CLASSES[y[i]]},{CLASSES[c]},{P[i,c]:.3f}\n")
