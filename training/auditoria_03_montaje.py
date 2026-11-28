import csv, random, numpy as np, cv2, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
rows=list(csv.DictReader(open(ROOT/"results/auditoria/meta.csv",encoding="utf-8")))
CL=["calle","desnivel","escalera_baja","escalera_sube","libre","obstaculo"]
random.seed(1)
def mont(sel,name,n=6,S=160):
    fila=[]
    for c in CL:
        d=[r for r in rows if sel(r) and r["clase"]==c]; random.shuffle(d)
        ims=[]
        for r in d[:n]:
            im=cv2.imread(str(ROOT/r["path"])); 
            h,w=im.shape[:2]; s=S/max(h,w); im=cv2.resize(im,(int(w*s),int(h*s)))
            can=np.zeros((S,S,3),np.uint8); can[:im.shape[0],:im.shape[1]]=im; ims.append(can)
        while len(ims)<n: ims.append(np.zeros((S,S,3),np.uint8))
        fila.append(np.hstack(ims))
    cv2.imwrite(str(ROOT/"results/auditoria"/name),np.vstack(fila))
mont(lambda r:r["src"]=="original" and r["split"]=="train","m_original.jpg")
mont(lambda r:r["src"]=="nueva" and r["split"]=="train","m_nueva.jpg")
mont(lambda r:r["src"]=="external","m_external.jpg")
mont(lambda r:r["split"]=="test","m_test.jpg")
