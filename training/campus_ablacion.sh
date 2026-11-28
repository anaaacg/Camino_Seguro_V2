#!/bin/bash
# Alcance campus: mismas semillas/receta que final15.sh pero SIN imagenes externas (Wikimedia). Se mide en videos_universidad (independiente).
cd "$(dirname "$0")"
for s in 1 2 3 4 5; do
  TAG=c_s$s SEED=$((s*13)) EPOCAS=40 SIN_EXTERNAL=1 TRAIN_SPLITS=train,validation,validation_nueva,test ../.venv/Scripts/python.exe exp15_entrenar.py > ../results/auditoria/log_c_s$s.txt 2>&1
done
for s in 1 2 3; do
  TAG=c80_s$s SEED=$((s*13)) EPOCAS=80 SIN_EXTERNAL=1 TRAIN_SPLITS=train,validation,validation_nueva,test ../.venv/Scripts/python.exe exp15_entrenar.py > ../results/auditoria/log_c80_s$s.txt 2>&1
done
echo FIN > ../results/auditoria/campus_abl.fin
