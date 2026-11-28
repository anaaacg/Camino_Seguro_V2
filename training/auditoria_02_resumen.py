import csv, collections, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
rows=list(csv.DictReader(open(ROOT/"results/auditoria/meta.csv",encoding="utf-8")))
C=collections.Counter
print("split x fuente:",sorted(C((r["split"],r["src"]) for r in rows).items()))
for k in sorted(set((r["split"],r["src"]) for r in rows)):
    d=[r for r in rows if (r["split"],r["src"])==k]
    w=np.median([int(r["w"]) for r in d]);h=np.median([int(r["h"]) for r in d])
    vert=np.mean([int(r["w"])<int(r["h"]) for r in d]);kb=np.median([int(r["size"]) for r in d])/1024
    ex=np.mean([r["exif_dt"]!="" for r in d])
    print(k,len(d),"mediana %dx%d"%(w,h),"vertical %.2f"%vert,"KB %.0f"%kb,"EXIF fecha %.2f"%ex,
          "modelos",C(r["exif_model"] for r in d).most_common(2))
print("clase por split/fuente:")
for k in sorted(set((r["split"],r["src"]) for r in rows)):
    c=C(r["clase"] for r in rows if (r["split"],r["src"])==k); print(k,dict(sorted(c.items())))
print("aspect ratios", C(round(int(r["w"])/int(r["h"]),2) for r in rows).most_common(6))
