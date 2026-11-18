# Tarefas

> Ordem de execução. `[P0]` = obrigatório para a entrega; `[P1]` = importante; `[P2]` = opcional.
> Cada tarefa cita os requisitos que cumpre. Marcar `[x]` ao concluir **com o teste/critério verificado**.

## Fase 0 — Fundação
- [x] T00 `[P0]` Estrutura de pastas, `config.yaml`, `.gitignore`, `requirements.txt` — CONST-04, 09
- [x] T01 `[P0]` Constituição e specs 01–09 — todas
- [x] T02 `[P0]` Obter FVC2004 DB1 e FVC2002 DB1 (sets A+B, `.tif` originais) pelo ESM oficial do Handbook, 3ª ed. — ver `docs/DATASETS.md`
- [ ] T03 `[P0]` Registrar EfficientNet-B0 com o professor e confirmar a família da Dupla 3 — CONST-11

## Fase 1 — Dados e protocolo (spec 01)
- [x] T10 `[P0]` `utils.py`: config, seed, hardware, sha256 — CONST-04
- [x] T11 `[P0]` `data.py`: indexação + validação da estrutura — REQ-DATA-01, 02
- [x] T12 `[P0]` `protocol.py` + `make_protocols.py`: splits + pares + manifest/README com hashes + `--verify` — REQ-PROT-01…07
- [x] T13 `[P0]` `tests/test_protocol.py`: disjunção, contagens, idempotência (11 testes passando) — critérios spec 01
- [x] T13b `[P0]` Rodar `make_protocols.py` nos dados reais; pares `full` idênticos às listas oficiais FVC (`tests/test_official_index.py`)
- [ ] T14 `[P1]` Enviar `protocols/` + hashes para a Dupla 3

## Fase 2 — Pré-processamento (spec 02)
- [x] T20 `[P0]` `quality.py` — REQ-QUAL-01…03
- [x] T21 `[P0]` `preprocessing.py` (ROI, cinza, janela fixa 400 px, mean_var/clahe/none, resize) — REQ-PRE-01…05
- [x] T22 `[P0]` `preprocess.py` + `plots.py`: cache, CSV de qualidade, figura do pipeline — REQ-PRE-06…08
- [x] T23 `[P0]` `tests/test_preprocessing.py` (16 testes) — critérios spec 02
- [x] T24 `[P0]` Executado nas duas bases: 880 + 880 amostras, FTA = 0%

## Fase 3 — Modelo e treino (spec 03)
- [x] T30 `[P0]` `model.py` + `losses.py` + `augment.py` + `engine.py` — REQ-MOD-01, 02
- [x] T31 `[P0]` `metrics.py` (EER/ROC/AUC/TAR@FAR, só numpy) + `tests/test_metrics.py` — REQ-MET-01…04
- [x] T32 `[P0]` `train.py` com validação por EER, early stopping, model card — REQ-TRN-01…08, REQ-MOD-03
- [x] T33 `[P0]` Treino de sanidade em CPU (16 dedos, 6 épocas): EER val 40% → 33%
- [x] T33b `[P0]` `setup_datasets.py` (download oficial + MD5) e `notebooks/colab_train.ipynb`
- [x] T34 `[P0]` Treino completo das seeds 42, 123 e 2026 (GTX 1650, local): EER val 14,73% / 14,36% / 14,85% — `results/train/`

## Fase 4 — Embeddings, threshold, Exp. A (specs 04, 05)
- [x] T40 `[P0]` `matching.py` + `extract_embeddings.py` (com tempo de inferência) — REQ-EMB-01, 02, REQ-MAT-01, 02
- [x] T41 `[P0]` `evaluate.py`: modo validação → `threshold.json`; modo teste → métricas — REQ-THR-01, 02, REQ-MET-05…08
- [x] T42 `[P0]` `plots.py`: ROC, DET, distribuições com τ
- [x] T43 `[P0]` Rodar o Exp. A nas 3 seeds (`results/A_fvc2004_seed*/`)
- [x] T44 `[P0]` `aggregate_seeds.py` + tabela padronizada §26 (`results/summary/standard_table.md`) — REQ-MET-09, 10
- [x] T45 `[P1]` `tests/test_metrics.py` — critérios spec 04/05 (feito junto com T31 + expandido na Fase 4)

## Fase 5 — Cross-dataset (spec 06)
- [x] T50 `[P0]` Exp. C: FVC2004 → FVC2002 (set A completo `results/C_fvc2004_to_fvc2002_seed*/` + pares de teste `results/C_fvc2004_to_fvc2002_test_seed*/`) — REQ-CROSS-01…04
- [x] T51 `[P1]` Matriz 2×2 em `results/summary/cross_matrix.md` (linha da Dupla 4 preenchida; pronta para receber os números da Dupla 3) — REQ-CROSS-06
- [ ] T52 `[P2]` Treinar na FVC2002 e avaliar na FVC2004 — REQ-CROSS-05

## Fase 6 — Robustez e ablação (specs 07, 08)
- [x] T60 `[P0]` `perturbations.py` + `robustness.py` (`results/D_robustness/` e `results/summary/robustness.md`, 2 perturbações × 4 níveis × 3 seeds) — REQ-ROB-01…06
- [x] T61 `[P0]` Ablação `no_normalization` (`results/ablation/no_normalization_*` e `results/summary/ablation.md`, in-domain + cross-dataset) — REQ-ABL-01…05
- [ ] T62 `[P2]` Ablação `no_roi` — REQ-ABL-05

## Fase 7 — Erros e entrega (spec 09)
- [x] T70 `[P0]` `error_analysis.py` + `results/errors/error_cases.md` com hipóteses (3 FM + 3 FNM in-domain e cross-dataset) — REQ-ERR-01…04
- [x] T71 `[P2]` Grad-CAM de similaridade nos casos de erro (`results/errors/` e `paper/figures/`) — REQ-ERR-05
- [x] T72 `[P0]` `run_all.sh` reproduzindo todo o pipeline na ordem correta
- [x] T73 `[P0]` README final (todos os itens da §23 + hardware real + tabelas de todos os experimentos)
- [ ] T74 `[P0]` Publicar o repositório (GitHub) + tag `final-v1.0`
- [ ] T75 `[P0]` Artigo (6–8 págs) em `paper/` e apresentação de 10 min
