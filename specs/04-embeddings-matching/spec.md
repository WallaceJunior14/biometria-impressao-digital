# Spec 04 — Extração de Embeddings, Matching e Threshold

**Status:** rascunho · **Constituição:** CONST-01, 03, 06, 08 · **Enunciado:** §5, §8, §11, §13

## Objetivo
Extrair o embedding de cada amostra uma única vez, calcular o score de cosseno para cada par do protocolo, definir o threshold na validação e congelá-lo.

```
amostra A → pré-proc → CNN → emb A ┐
                                   ├→ cosseno → score → (score ≥ τ ?) → genuíno / impostor
amostra B → pré-proc → CNN → emb B ┘
```

## Requisitos

| ID | Requisito |
|---|---|
| REQ-EMB-01 | `extract_embeddings.py --checkpoint ... --dataset <db> --split <split>` salva `embeddings.npz` (`sample_ids`, `embeddings` float32 N×256, `fta_mask`). |
| REQ-EMB-02 | Medir o tempo médio de inferência por amostra (batch 1, com aquecimento) e registrar o hardware (GPU, CPU, versões de torch/CUDA). |
| REQ-MAT-01 | `matching.cosine(a, b)` sobre vetores L2-normalizados; score ∈ [-1, 1]. |
| REQ-MAT-02 | Gerar `scores.csv` com as colunas exatas `amostra_1,amostra_2,tipo,score` (`tipo` ∈ {genuine, impostor}), 4 casas decimais. |
| REQ-THR-01 | Threshold τ = ponto de EER nos scores de **validação**; salvar `threshold.json` (`value`, `rule`, `source_split`, `checkpoint_hash`, `timestamp`). |
| REQ-THR-02 | A avaliação no teste **lê** `threshold.json` e nunca o recalcula; se o arquivo não existir, aborta. |
| REQ-THR-03 | Cross-dataset usa o τ da base de origem (cenário realista) e reporta também o EER da base de destino como referência (sem usá-lo para decisão). |

## Critérios de aceite
- [ ] `scores.csv` tem exatamente o número de linhas dos pares do protocolo (menos os pares FTA, que vão para a contagem de FTA).
- [ ] `threshold.json` tem timestamp anterior a qualquer `metrics.json` de teste do mesmo checkpoint.
- [ ] Teste unitário: cosseno de um vetor com ele mesmo = 1; vetores ortogonais = 0.
