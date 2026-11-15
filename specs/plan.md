# Plano Técnico

> O **como** das specs 01–09. Stack, módulos, fluxo de dados e comandos.

## Stack
- Python 3.10+, PyTorch 2.x + CUDA, `timm` (EfficientNet-B0), OpenCV/scikit-image (pré-processamento), scikit-learn (ROC/AUC), pandas, matplotlib/seaborn, PyYAML, pytest.
- Treino em GPU (local ou Colab/Kaggle); avaliação roda também em CPU.

## Mapa módulo → spec

| Arquivo | Responsabilidade | Spec |
|---|---|---|
| `src/fingerprint/utils.py` | `load_config`, `set_seed`, `hardware_info`, `sha256`, overrides de config | todas |
| `src/fingerprint/data.py` | indexar FVC, ler CSVs de protocolo, `Dataset` PyTorch | 01, 03 |
| `src/fingerprint/quality.py` | std global, fração de foreground, flag FTA | 02 |
| `src/fingerprint/preprocessing.py` | cinza → ROI → normalização → resize → tensor | 02 |
| `src/fingerprint/model.py` | `FingerprintEmbedder` (EfficientNet-B0 + head 256-d + L2), congelamento | 03 |
| `src/fingerprint/losses.py` | `ArcFaceHead` | 03 |
| `src/fingerprint/matching.py` | cosseno, montagem de `scores.csv` | 04 |
| `src/fingerprint/metrics.py` | FMR/FNMR/EER/ROC/AUC/TAR@FAR, threshold no EER | 04, 05 |
| `src/fingerprint/perturbations.py` | blur, rotação | 07 |
| `src/fingerprint/plots.py` | ROC, DET, distribuições, curvas, figuras de erro | 05, 07, 09 |
| `make_protocols.py` | gera `protocols/<db>/*.csv` + README com hashes | 01 |
| `preprocess.py` | QC + cache + figura do pipeline | 02 |
| `train.py` | fine-tuning, validação por EER, checkpoint, `model_card.json` | 03 |
| `extract_embeddings.py` | embeddings + tempo de inferência | 04 |
| `evaluate.py` | threshold (val) ou métricas (teste/cross) → `scores.csv`, `metrics.json`, figuras | 04, 05, 06 |
| `robustness.py` | Exp. D | 07 |
| `ablation.py` | orquestra retreino das variantes | 08 |
| `error_analysis.py` | seleção e figuras de FM/FNM | 09 |
| `aggregate_seeds.py` | média ± desvio, tabelas padronizadas | 05, 06, 08 |
| `run_all.sh` | reproduz tudo, na ordem | CONST-04 |

## Fluxo de dados

```
datasets/  ──make_protocols──▶ protocols/<db>/{train,validation,test}.csv + *_pairs.csv
    │
    └─preprocess──▶ cache/processed/<variante>/<db>/*.png  +  results/quality/<variante>/<db>_quality.csv  +  paper/figures/pipeline_<db>.png
                          │
                 train.py (seed s) ──▶ checkpoints/fvc2004_seed<s>/best.pt + model_card.json
                          │
       evaluate.py --split validation ──▶ threshold.json  (CONGELADO)
                          │
       evaluate.py --split test                ──▶ results/A_fvc2004_seed<s>/
       evaluate.py --target fvc2002_db1        ──▶ results/C_fvc2004_to_fvc2002_seed<s>/
       robustness.py                           ──▶ results/D_robustness/...
       ablation.py                             ──▶ results/ablation/...
       error_analysis.py                       ──▶ results/errors/...
       aggregate_seeds.py                      ──▶ results/summary/*.md|json
```

## Comandos-alvo (README)

```bash
python make_protocols.py --config config.yaml
python preprocess.py --config config.yaml --dataset all
python train.py --config config.yaml --dataset fvc2004_db1 --seed 42
python evaluate.py --config config.yaml --checkpoint checkpoints/fvc2004_seed42/best.pt --split validation   # → threshold
python evaluate.py --config config.yaml --checkpoint checkpoints/fvc2004_seed42/best.pt --split test
python evaluate.py --config config.yaml --checkpoint checkpoints/fvc2004_seed42/best.pt --target fvc2002_db1 --split full
python robustness.py --config config.yaml --checkpoint checkpoints/fvc2004_seed42/best.pt
python ablation.py --config config.yaml --variant no_normalization --seed 42
python error_analysis.py --config config.yaml --exp A_fvc2004_seed42
python aggregate_seeds.py --config config.yaml
```

## Orçamento de GPU (estimativa)
480 imagens de treino × 60 épocas ≈ poucos minutos por seed numa GPU comum. Total previsto: 3 seeds (A) + 1–3 seeds × 2 variantes (ablação) + 1 seed opcional na FVC2002 → **< 2 h de GPU**. A avaliação (embeddings de 800 imagens + 316 mil cossenos) leva segundos.

## Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Overfitting (480 imgs) | pré-treino, augmentação, early stopping por EER de validação |
| Prazo curto | ordem de prioridade nas tasks; itens opcionais marcados |
| Divergir da Dupla 3 no pré-processamento/pares | compartilhar `protocols/` + hashes e `config.yaml` (seção `preprocessing`) |
| Datasets com estrutura diferente da esperada | `data.py` valida e falha com mensagem clara (REQ-DATA-02) |
