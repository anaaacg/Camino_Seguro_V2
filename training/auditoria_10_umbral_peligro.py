"""Curva de umbral de peligro agregado (desnivel+escaleras+obstaculo) con el ensemble 6+11+12 (pesos iguales), fuera de muestra."""
import numpy as np
from cs_lib import *
rows = cargar_meta(); y = np.array([int(r["label"]) for r in rows]); sp = np.array([r["split"] for r in rows])
for s in ["validation", "validation_nueva"]:
    P = np.mean([np.load(ROOT / f"results/experimento_14/old_e{e}/prob_{s}.npy") for e in (6, 11, 12)], 0)
    yy = y[sp == s]; pel = P[:, PELIGRO].sum(1); haz = np.isin(yy, PELIGRO)
    print(s, "n_peligro", haz.sum(), "n_libre", (yy == LIBRE).sum(), "n_calle", (yy == 0).sum())
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        print("  t=%.1f  peligros detectados %.0f%%  falsas alarmas en libre %.0f%%  en calle %.0f%%" %
              (t, 100 * (pel[haz] >= t).mean(), 100 * (pel[yy == LIBRE] >= t).mean(), 100 * (pel[yy == 0] >= t).mean()))
    pred = P.argmax(1)
    print("  argmax: peligros detectados %.0f%% (como cualquier clase peligrosa), falsas alarmas libre %.0f%%" % (100 * np.isin(pred[haz], PELIGRO).mean(), 100 * np.isin(pred[yy == LIBRE], PELIGRO).mean()))
