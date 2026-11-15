# Spec 05 — Avaliação e Métricas (Experimento A)

**Status:** rascunho · **Constituição:** CONST-03, 08, 10 · **Enunciado:** §14, §15, §16.1, §17, §18, §25, §26

## Objetivo
Calcular todas as métricas obrigatórias a partir de `scores.csv` + `threshold.json` e produzir as figuras e a tabela padronizada.

## Requisitos

| ID | Requisito |
|---|---|
| REQ-MET-01 | FMR e FNMR no threshold congelado. |
| REQ-MET-02 | EER (interpolado na curva DET) e o threshold do EER *do próprio conjunto*, só como informação. |
| REQ-MET-03 | Curva ROC + AUC (`sklearn`). |
| REQ-MET-04 | TAR@FAR=1% e TAR@FAR=0,1%, com aviso em `metrics.json` quando nº impostores × FAR < 10 (estimativa instável). |
| REQ-MET-05 | Taxa de FTA (amostras e pares afetados). |
| REQ-MET-06 | Eficiência: nº de parâmetros, tamanho do checkpoint (MB), tempo médio de inferência (ms/amostra) e hardware. |
| REQ-MET-07 | `metrics.json` segue o schema da tabela padronizada (§26): modalidade, dataset, cnn, pre_treinamento, n_parametros, dim_embedding, matching, threshold, eer, auc, fmr, fnmr, tar_at_far_1, fta, tempo_inferencia_ms, tamanho_modelo_mb, hardware, + `seed`, `protocol`, `impostor_mode`, `n_genuine`, `n_impostor`. |
| REQ-MET-08 | Figuras: `roc.png`, `det.png`, `distributions.png` (histograma/KDE genuíno × impostor com linha vertical no threshold). |
| REQ-MET-09 | `aggregate_seeds.py` combina as 3 seeds → `results/summary/<exp>_mean_std.json` e uma tabela markdown/LaTeX com média ± desvio. |
| REQ-MET-10 | `results/summary/standard_table.md` com a tabela padronizada (§26) preenchida. |

## Experimento A — base principal
- Modelo: melhor checkpoint por seed, treinado na FVC2004 DB1.
- Avaliação: pares de teste in-domain (`exhaustive` como principal e `fvc` como secundário).
- Saída: `results/A_fvc2004_seed{s}/` + agregação.

## Critérios de aceite
- [ ] O EER calculado bate com uma implementação de referência num caso sintético (teste unitário).
- [ ] Figuras legíveis em escala de cinza (o artigo pode ser impresso).
- [ ] `metrics.json` valida contra o schema (teste automatizado).
