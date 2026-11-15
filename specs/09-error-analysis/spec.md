# Spec 09 — Análise de Erros

**Status:** rascunho · **Constituição:** CONST-12 · **Enunciado:** §19

## Objetivo
Selecionar e explicar falsos matches e falsos non-matches.

## Requisitos

| ID | Requisito |
|---|---|
| REQ-ERR-01 | A partir do `scores.csv` de teste (Exp. A, seed 42) e do τ congelado, selecionar os **3 falsos matches** de maior score (impostores acima de τ) e os **3 falsos non-matches** de menor score (genuínos abaixo de τ). Se houver menos de 3 erros, pegar os casos mais próximos de τ e declarar isso. |
| REQ-ERR-02 | Para cada caso, gerar uma figura com as duas imagens brutas, as duas pré-processadas, o score, o τ e as medidas de qualidade (std, fração de foreground). |
| REQ-ERR-03 | Repetir para o cross-dataset (FVC2002), onde se esperam mais erros. |
| REQ-ERR-04 | Gerar `results/errors/error_cases.md` com uma linha por caso: arquivos, score, τ, hipótese (captura parcial, rotação, baixa qualidade, ruído, pressão/distorção), preenchida manualmente após inspeção. |
| REQ-ERR-05 | (Opcional) mapa de saliência Grad-CAM nos casos de erro para apoiar a hipótese. |

## Critérios de aceite
- [ ] ≥ 3 FM e ≥ 3 FNM com figura e hipótese técnica escrita.
