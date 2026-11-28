"""Re-evalua modelos existentes en validation / validation_nueva con 2 preprocesados:
letterbox (resize_with_pad, como train.py) vs estirado (resizeBilinear, como la app). NO usa test."""
import os, csv, json, numpy as np, tensorflow as tf
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, accuracy_score
ROOT=Path(__file__).resolve().parent.parent; A=ROOT/"results/auditoria"
rows=list(csv.DictReader(open(A/"meta.csv",encoding="utf-8")))
def load(split,mode,S=128):
    X=[];Y=[]
    for r in rows:
        if r["split"]!=split: continue
        im=tf.image.convert_image_dtype(tf.io.decode_image(tf.io.read_file(str(ROOT/r["path"])),channels=3,expand_animations=False),tf.float32)
        im=tf.image.resize_with_pad(im,S,S,antialias=True) if mode=="pad" else tf.image.resize(im,[S,S],antialias=False)
        X.append(im.numpy());Y.append(int(r["label"]))
    return np.array(X),np.array(Y)
data={(s,m):load(s,m) for s in ["validation","validation_nueva"] for m in ["pad","stretch"]}
res={}
for e in [4,6,9,11,12,13]:
    for f in ["best_model.keras","best_original.keras","camino_seguro.keras","camino_seguro.h5"]:
        p=ROOT/"models"/f"experimento_{e}"/f
        if not p.exists(): continue
        try: m=tf.keras.models.load_model(p,compile=False)
        except Exception as ex: print("fallo",p,str(ex)[:80]); continue
        sz=m.input_shape[1]
        line=[]
        for s in ["validation","validation_nueva"]:
            for mode in ["pad","stretch"]:
                if sz!=128:
                    X,Y=load(s,mode,sz)
                else: X,Y=data[(s,mode)]
                pr=m.predict(X,verbose=0,batch_size=64).argmax(1)
                line.append(f"{s[:8]}/{mode}={balanced_accuracy_score(Y,pr)*100:.1f}")
        print(f"exp{e} {f:22s} in={sz}",*line,flush=True)
        break  # primer archivo valido por experimento
