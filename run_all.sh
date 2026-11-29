#!/usr/bin/env bash
# Pipeline completo. Todas as etapas são retomáveis: se o PC desligar no meio, é só rodar de novo.
#   ./run_all.sh            (log em logs/run_all.log)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}   # ambiente com requirements.txt
mkdir -p logs outputs
export TF_CPP_MIN_LOG_LEVEL=3

# Roda um detector no WIDER em lotes de 150 imagens, com teto de 5 GB de RAM por lote
# (o TF acumula memória entre formatos de imagem; sem teto, um estouro derruba a sessão inteira).
wider() {
  while [ "$(find outputs/wider_preds/$1 -name '*.txt' 2>/dev/null | wc -l)" -lt 3226 ]; do
    systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 $PY src/detect_wider.py "$1" --max-new 150 || sleep 5
    find outputs/wider_preds/$1 -name '*.tmp' -delete
  done
}

echo "[$(date +%T)] Parte A: detecção no WIDER FACE (validação)"
$PY src/download_wider.py
$PY src/detect_wider.py haar
wider mtcnn
wider mtcnn_artigo
$PY src/eval_wider.py haar mtcnn mtcnn_artigo

echo "[$(date +%T)] Classificadores: fine-tuning da ResNet-18 (GPU, ~25 min; pulado se models/ já tem os pesos)"
for ds in rafdb fer2013; do
  [ -f models/${ds}_resnet18.pt ] || $PY src/train_classifier.py $ds
done
$PY src/verify_checkpoints.py

echo "[$(date +%T)] Parte B: amostra do ExpW, detecção e classificação"
[ -f outputs/expw_sample.csv ] || $PY src/sample_expw.py
$PY src/detect_expw.py expw rafdb fer2013
$PY src/classify_expw.py
echo "[$(date +%T)] fim"
