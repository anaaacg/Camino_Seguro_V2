"""Fuga entre splits y baselines clasicos (HOG / miniaturas) -> results/auditoria/fuga.txt"""
import csv, numpy as np
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
ROOT=Path(__file__).resolve().parent.parent; A=ROOT/"results/auditoria"
rows=list(csv.DictReader(open(A/"meta.csv",encoding="utf-8"))); z=np.load(A/"feats.npz")
y=np.array([int(r["label"]) for r in rows]); sp=np.array([r["split"] for r in rows]); src=np.array([r["src"] for r in rows])
T=z["thumbs"].reshape(len(rows),-1).astype(np.float32)/255
T=T-T.mean(1,keepdims=True); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-8
H=z["hog"]
out=[]
def P(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)
tr=sp=="train"
def nn(q,ref,self_ex=False):
    S=T[q]@T[ref].T
    if self_ex: np.fill_diagonal(S,-1)
    j=S.argmax(1); return S.max(1),j
P("== Similitud coseno (miniaturas 32x32 sin media) al vecino mas cercano en TRAIN")
for name in ["train","validation","validation_nueva","test"]:
    q=np.where(sp==name)[0]; ref=np.where(tr)[0]
    s,j=nn(q,ref,self_ex=(name=="train"))
    lab=y[ref][j]==y[q]
    P(f"{name:17s} n={len(q):4d} sim mediana={np.median(s):.3f} p10={np.percentile(s,10):.3f} frac>0.95={np.mean(s>0.95):.2f} frac>0.90={np.mean(s>0.90):.2f}  vecino misma clase={lab.mean():.2f}  (sim>0.95 misma clase={lab[s>0.95].mean() if (s>0.95).any() else float('nan'):.2f})")
P("\n== Dentro de cada split (vecino mas cercano excluyendose a si mismo)")
for name in ["validation","validation_nueva","test"]:
    q=np.where(sp==name)[0]; s,j=nn(q,q,True)
    P(f"{name:17s} sim mediana={np.median(s):.3f} frac>0.95={np.mean(s>0.95):.2f}")
P("\n== Fuga val->test (vecino en test para cada val) y nueva->train por fuente")
q=np.where(sp=="validation")[0]; r=np.where(sp=="test")[0]; S=(T[q]@T[r].T).max(1); P("validation->test frac>0.95",np.mean(S>0.95),"mediana",np.median(S))
for s_ in ["original","nueva","external"]:
    q=np.where(tr&(src==s_))[0]; ref=np.where(tr&(src!=s_))[0]; S=(T[q]@T[ref].T).max(1)
    P(f"train/{s_} -> otras fuentes de train: sim mediana {np.median(S):.3f}")
P("\n== Baselines clasicos (entrenan en train, evalua en val/nueva/test) - SOLO diagnostico")
def feat_color(idx):
    t=z["thumbs"][idx]
    out=[]
    for im in t:
        h=np.concatenate([np.histogram(im[...,c],bins=8,range=(0,255))[0] for c in range(3)]).astype(np.float32); out.append(h/h.sum()*3)
    return np.array(out)
for nombre,X in [("HOG64",H),("miniatura32",T),("HOG+color",np.hstack([H,feat_color(np.arange(len(rows)))]))]:
    sc=StandardScaler().fit(X[tr]); Xs=sc.transform(X)
    pca=PCA(100,random_state=0).fit(Xs[tr]); Xp=pca.transform(Xs)
    for cname,clf in [("SVM-rbf",SVC(C=3,class_weight="balanced"))]:
        clf.fit(Xp[tr],y[tr])
        res=[]
        for n in ["validation","validation_nueva","test"]:
            m=sp==n; p=clf.predict(Xp[m]); res.append(f"{n}: BA={balanced_accuracy_score(y[m],p)*100:.1f}% acc={accuracy_score(y[m],p)*100:.1f}%")
        P(nombre,cname," | ".join(res))
# shortcut: clasificar la clase usando solo metadatos triviales (fuente, aspecto, tamano archivo)
P("\n== Atajos: predecir clase solo con (fuente) usando prior por fuente en train")
import collections
prior={s_:collections.Counter(y[tr&(src==s_)]) for s_ in ["original","nueva","external"]}
for s_,c in prior.items(): P(s_,{k:round(v/sum(c.values()),2) for k,v in sorted(c.items())})
open(A/"fuga.txt","w",encoding="utf-8").write("\n".join(out))
