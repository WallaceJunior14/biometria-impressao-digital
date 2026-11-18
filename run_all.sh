#!/usr/bin/env bash
# =============================================================================
# Reproduz todo o pipeline e todos os resultados do artigo na ordem correta
# (CONST-04, §20, §22, §23).
#
# Uso:
#   bash run_all.sh                 # usa checkpoints existentes se já treinados, ou treina do zero
#   bash run_all.sh --retrain       # força novo treino das 3 seeds e da ablação
#   bash run_all.sh --eval-only     # pula o treino (requer checkpoints/ já gerados)
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"

RETRAIN=0
EVAL_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --retrain)   RETRAIN=1 ;;
        --eval-only) EVAL_ONLY=1 ;;
        *) echo "Argumento desconhecido: $arg" >&2; exit 2 ;;
    esac
done

if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    PY="python"
fi

echo "=== [1/8] Datasets e verificação de protocolos (Fase 1) ==="
if [ ! -d "datasets/FVC2004_DB1" ] || [ ! -d "datasets/FVC2002_DB1" ]; then
    "$PY" setup_datasets.py
fi
"$PY" make_protocols.py --verify

echo "=== [2/8] Controle de qualidade e pré-processamento (Fase 2) ==="
"$PY" preprocess.py --config config.yaml

echo "=== [3/8] Treino das 3 seeds na FVC2004 DB1 (Fase 3: seeds 42, 123, 2026) ==="
for SEED in 42 123 2026; do
    CKPT="checkpoints/fvc2004_db1_full_seed${SEED}/best.pt"
    if [ "$EVAL_ONLY" -eq 0 ] && { [ "$RETRAIN" -eq 1 ] || [ ! -f "$CKPT" ]; }; then
        "$PY" train.py --config config.yaml --seed "$SEED"
    else
        echo "[seed $SEED] usando checkpoint existente: $CKPT"
    fi
done

echo "=== [4/8] Experimento A (in-domain FVC2004) e Experimento C (cross-dataset FVC2002) (Fases 4 e 5) ==="
for SEED in 42 123 2026; do
    CKPT="checkpoints/fvc2004_db1_full_seed${SEED}/best.pt"
    "$PY" evaluate.py --config config.yaml --checkpoint "$CKPT" --split validation
    "$PY" evaluate.py --config config.yaml --checkpoint "$CKPT" --split test
    "$PY" evaluate.py --config config.yaml --checkpoint "$CKPT" --target fvc2002_db1 --split full
    "$PY" evaluate.py --config config.yaml --checkpoint "$CKPT" --target fvc2002_db1 --split test
done
"$PY" extract_embeddings.py --config config.yaml --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt --split test

echo "=== [5/8] Experimento D — Robustez a blur e rotação (Fase 6, Spec 07) ==="
"$PY" robustness.py --config config.yaml

echo "=== [6/8] Estudo de ablação — no_normalization (Fase 6, Spec 08) ==="
if [ "$RETRAIN" -eq 1 ]; then
    "$PY" ablation.py --config config.yaml --variant no_normalization --seed 42 --retrain
else
    "$PY" ablation.py --config config.yaml --variant no_normalization --seed 42
fi

echo "=== [7/8] Análise de erros + Grad-CAM e agregação final de tabelas (Fase 7, Spec 09) ==="
"$PY" error_analysis.py --config config.yaml
"$PY" aggregate_seeds.py --config config.yaml

echo "=== [8/8] Suíte de testes automatizados (critérios de aceite das specs 01-09) ==="
"$PY" -m pytest -q
echo "Pipeline completo concluído com sucesso. Resultados em results/summary/."
