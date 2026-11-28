#!/bin/bash
# MODELO FINAL CAMPUS: 5 semillas, 40 epocas, todo el material propio + externas + 14 escaleras + TODOS los fotogramas de videos_universidad (sin medicion independiente propia;
# la cifra honesta es la de v2_s* con clips retenidos, ver INFORME.md).
cd "$(dirname "$0")"
for s in 1 2 3 4 5; do
  TAG=k_s$s SEED=$((s*17)) EPOCAS=40 EXTRA=extra_todo TRAIN_SPLITS=train,validation,validation_nueva,test ../.venv/Scripts/python.exe exp15_entrenar.py > ../results/auditoria/log_k_s$s.txt 2>&1
done
echo FIN > ../results/auditoria/final_campus.fin
