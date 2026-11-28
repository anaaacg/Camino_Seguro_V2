"""Construye grupos de escena (clustering jerarquico sobre miniaturas+HOG) para train+validation+validation_nueva+test.
Salida: results/auditoria/grupos.csv (columna grupo). Los grupos nunca se mezclan entre splits: se agrupa por split."""
import csv, numpy as np
from pathlib import Path
from scipy.cluster.hierarchy import linkage, fcluster
ROOT=Path(__file__).resolve().parent.parent; A=ROOT/"results/auditoria"
rows=list(csv.DictReader(open(A/"meta.csv",encoding="utf-8"))); z=np.load(A/"feats.npz")
T=z["thumbs"].reshape(len(rows),-1).astype(np.float32)/255; T=T-T.mean(1,keepdims=True); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-8
H=z["hog"]; H=H/(np.linalg.norm(H,axis=1,keepdims=True)+1e-8)
F=np.hstack([T,H])/np.sqrt(2)
sp=np.array([r["split"] for r in rows]); y=np.array([int(r["label"]) for r in rows])
import sys
for DIST in [0.35,0.5,0.65]:
    g=np.zeros(len(rows),int); off=0
    for s in ["train","validation","validation_nueva","test"]:
        idx=np.where(sp==s)[0]
        L=linkage(F[idx],"average",metric="cosine")
        c=fcluster(L,DIST,"distance"); g[idx]=c+off; off+=c.max()+1
    n={s:len(set(g[sp==s])) for s in ["train","validation","validation_nueva","test"]}
    sizes=np.bincount(g[g>0] if False else g)
    print("dist",DIST,"grupos",n,"mayor grupo",sizes.max(),"mediana",np.median(sizes[sizes>0]))
    if DIST==0.5:
        for r,gi in zip(rows,g): r["grupo"]=int(gi)
        with open(A/"grupos.csv","w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        # pureza de etiqueta por grupo
        imp=[(np.bincount(y[g==k]).max()/np.sum(g==k)) for k in set(g) if np.sum(g==k)>=3]
        print("pureza media de etiqueta en grupos>=3:",np.mean(imp))
