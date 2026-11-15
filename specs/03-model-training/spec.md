# Spec 03 — Modelo e Treinamento

**Status:** rascunho · **Constituição:** CONST-01, 03, 04, 10 · **Enunciado:** §4, §9, §17, §18

## Objetivo
Fazer fine-tuning de uma EfficientNet-B0 pré-treinada para produzir embeddings discriminativos de impressão digital, usando ArcFace sobre as identidades de treino da FVC2004 DB1.

## Arquitetura

```
imagem 3×224×224
  → EfficientNet-B0 (timm, ImageNet-1k)   # features 1280-d após global average pooling
  → Dropout(0.2) → Linear(1280→256) → BatchNorm1d(256)
  → L2-normalize                           = EMBEDDING (256-d)
  → [só no treino] ArcFace head (256 → 60 classes, s=30, m=0.5)
```

## Requisitos

| ID | Requisito |
|---|---|
| REQ-MOD-01 | `model.py` expõe `FingerprintEmbedder.forward(x) -> (B, 256)` L2-normalizado, sem cabeça de classe. |
| REQ-MOD-02 | Cabeça ArcFace em `losses.py`, separada do embedder e **não** salva no checkpoint de inferência. |
| REQ-MOD-03 | Registrar em `model_card.json`: arquitetura, origem dos pesos, dataset de pré-treino, camadas congeladas/treinadas por fase, loss, dimensão do embedding, nº de parâmetros (total e treináveis) e tamanho do arquivo em MB. |
| REQ-TRN-01 | Treinar apenas com `protocols/fvc2004_db1/train.csv`. |
| REQ-TRN-02 | Augmentação só no treino: rotação ±20°, translação 10%, escala 0,9–1,1, *random erasing* (captura parcial), blur leve e **jitter de brilho/contraste** (neutraliza a variação do tom de fundo entre imagens, D-06 da spec 02). Aplicada sobre o PNG 224×224 do cache (`cache/processed/full/`). |
| REQ-TRN-03 | Congelamento progressivo: stem + 3 primeiros blocos congelados até a época 5; depois tudo treinável, com LR diferenciada (backbone 1e-4, cabeça 1e-3). |
| REQ-TRN-04 | A cada época, calcular o EER na validação (pares de validação, cosseno); salvar o melhor checkpoint por EER de validação; *early stopping* com paciência 10. |
| REQ-TRN-05 | Seeds 42, 123 e 2026 (`torch`, `numpy`, `random`, cuDNN determinístico quando possível). Uma pasta por seed. |
| REQ-TRN-06 | Log por época (loss, val EER, LR, tempo) em `results/train_<db>_seed<s>/history.csv` + curva `training_curves.png`. |
| REQ-TRN-07 | Mixed precision (AMP) na GPU; também roda em CPU (lento) para depuração. |
| REQ-TRN-08 | O conjunto de teste **nunca** é carregado por `train.py` (verificável por inspeção e por teste). |

## Critérios de aceite
- [ ] Embedding com norma 1 (±1e-5).
- [ ] Checkpoint de inferência carregável sem a cabeça ArcFace.
- [ ] `model_card.json` completo.
- [ ] As 3 seeds treinadas, com `history.csv` cada uma.
- [ ] O EER de validação cai nas primeiras épocas (verificação de sanidade).

## Riscos
- **Poucos dados** (60 dedos × 8 = 480 imagens) → overfitting. Mitigação: pré-treino, augmentação forte, early stopping, embedding pequeno (256).
- Se o ArcFace não convergir, a alternativa documentada é Triplet Loss com *batch-hard mining* (mesmo embedder).
