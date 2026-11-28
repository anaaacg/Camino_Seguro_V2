#!/bin/bash
# Como final15.sh (con externas) + 14 escaleras extra de Wikimedia (EXTRA=extra_escaleras). Se mide en videos_universidad.
cd "$(dirname "$0")"
for s in 1 2 3 4 5; do
  TAG=e_s$s SEED=$((s*13)) EPOCAS=40 EXTRA=extra_escaleras TRAIN_SPLITS=train,validation,validation_nueva,test ../.venv/Scripts/python.exe exp15_entrenar.py > ../results/auditoria/log_e_s$s.txt 2>&1
done
echo FIN > ../results/auditoria/campus_extra.fin
