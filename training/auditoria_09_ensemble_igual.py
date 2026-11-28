"""Ensembles de pesos IGUALES (sin ajustar pesos en validacion) con probabilidades de modelos antiguos."""
import itertools, numpy as np
from cs_lib import *
rows = cargar_meta()
y = np.array([int(r["label"]) for r in rows]); sp = np.array([r["split"] for r in rows]); g = np.array([int(r["grupo"]) for r in rows])
P = {e: {s: np.load(ROOT / f"results/experimento_14/old_e{e}/prob_{s}.npy") for s in ["validation", "validation_nueva"]} for e in [6, 9, 11, 12, 13]}
res = []
for k in (1, 2, 3, 4, 5):
    for comb in itertools.combinations([6, 9, 11, 12, 13], k):
        l = []
        for s in ["validation", "validation_nueva"]:
            p = np.mean([P[e][s] for e in comb], 0).argmax(1); m = sp == s
            l.append(metricas(y[m], p))
        res.append((comb, l))
for comb, l in sorted(res, key=lambda t: -(0.5 * t[1][0]["ba"] + 0.5 * t[1][1]["ba"]))[:8]:
    print(comb, "val BA %.1f nueva BA %.1f | peligro->libre val %.1f%% nueva %.1f%%" % (l[0]["ba"] * 100, l[1]["ba"] * 100, l[0]["peligro_a_libre"] * 100, l[1]["peligro_a_libre"] * 100))
