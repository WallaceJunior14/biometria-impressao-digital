# Spec 08 — Estudo de Ablação

**Status:** rascunho · **Constituição:** CONST-04, 12 · **Enunciado:** §16.5

## Objetivo
Medir a contribuição real de etapas do pré-processamento.

## Variantes

| Variante | Mudança | Prioridade |
|---|---|---|
| `full` | pipeline completo (referência = Exp. A) | — |
| `no_normalization` | `normalization.method = none` | **obrigatória** (exemplo do enunciado) |
| `no_roi` | sem segmentação/recorte; só resize da imagem inteira | se der tempo |

## Requisitos

| ID | Requisito |
|---|---|
| REQ-ABL-01 | Cada variante é **retreinada** com o mesmo pipeline modificado em treino, validação e teste (a ablação mede a etapa, não um *mismatch*). |
| REQ-ABL-02 | Mesmos pares, seeds e hiperparâmetros da variante `full`; muda só a etapa removida. |
| REQ-ABL-03 | Se o orçamento de GPU apertar: 1 seed (42) por variante, declarado no artigo. |
| REQ-ABL-04 | Saída: `results/ablation/<variante>_seed<s>/` + `results/summary/ablation.md` (EER, AUC, FNMR@τ, Δ em relação a `full`). |
| REQ-ABL-05 | Ablação também avaliada no cross-dataset (a normalização deve importar mais quando o sensor muda — hipótese a testar). |

## Critérios de aceite
- [ ] Tabela de ablação com Δ EER e discussão.
