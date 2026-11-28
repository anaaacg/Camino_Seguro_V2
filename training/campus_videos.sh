#!/bin/bash
# v_s*: con externas + 14 escaleras Wikimedia + fotogramas de escaleras del primer bloque de recorridos del campus (EXTRA con 2 csv). Evaluar con SOLO_TEST=1.
cd "$(dirname "$0")"
cat ../results/auditoria/extra_escaleras.csv > ../results/auditoria/extra_ev.csv; tail -n +2 ../results/auditoria/extra_videos.csv >> ../results/auditoria/extra_ev.csv
for s in 1 2 3 4 5; do
  TAG=v2_s$s SEED=$((s*13)) EPOCAS=40 EXTRA=extra_ev TRAIN_SPLITS=train,validation,validation_nueva,test ../.venv/Scripts/python.exe exp15_entrenar.py > ../results/auditoria/log_v2_s$s.txt 2>&1
done
echo FIN > ../results/auditoria/campus_videos.fin
