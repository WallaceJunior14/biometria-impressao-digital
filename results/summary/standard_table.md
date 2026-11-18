# Tabela Padronizada de Resultados (§26) — Experimento A

> Gerado automaticamente por `aggregate_seeds.py` a partir dos `metrics.json` das seeds 42, 123, 2026.

## Protocolo principal (`impostor_mode = exhaustive`)

| Informação | Resultado |
|---|---|
| **Modalidade** | Impressão digital (verificação 1:1) |
| **Dataset** | fvc2004_db1 / test (560 pares genuínos, 12.160 impostores — modo `exhaustive`) |
| **CNN** | `efficientnet_b0` (EfficientNet-B0) |
| **Pré-treinamento** | timm / ImageNet-1k → fine-tuning com ArcFace (s=30, m=0,5) em `fvc2004_db1` |
| **Nº de parâmetros** | 4.335.740 (4.34 M, inferência sem ArcFace) |
| **Dimensão do embedding** | 256 (L2-normalizado) |
| **Matching** | Similaridade de cosseno |
| **Threshold** | 0.2105 ± 0.0054 (definido no EER de `fvc2004_db1 / validation` e congelado) |
| **EER** | 15.02% ± 0.64% |
| **AUC** | 0.9262 ± 0.0048 |
| **FMR** | 15.69% ± 0.64% (no threshold congelado) |
| **FNMR** | 14.23% ± 0.81% (no threshold congelado) |
| **TAR@FAR=1%** | 36.79% ± 1.46% |
| **FTA** | 0.00% ± 0.00% (0 / 160 amostras rejeitadas) |
| **Tempo de inferência** | 7.19 ± 0.43 ms/amostra (NVIDIA GeForce GTX 1650, batch 1) |
| **Tamanho do modelo** | 16.81 MB (`best.pt`, fp32) |
| **Hardware** | NVIDIA GeForce GTX 1650 (3.6 GB, CUDA 12.4) · PyTorch 2.6.0+cu124 · 12 vCPUs · em CPU: 20.56 ± 0.54 ms/amostra |
| **Seeds** | 42, 123, 2026 (média ± desvio-padrão amostral, n=3) |

### Resultados por seed

| Seed | Melhor época | Threshold τ (val) | EER teste | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | TAR@FAR=0,1% | d' | Tempo GPU (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 35 | 0.2135 | 15.71% | 0.9216 | 16.43% | 15.00% | 35.18% | 14.29% | 2.06 | 7.68 |
| 123 | 39 | 0.2136 | 14.91% | 0.9312 | 15.30% | 14.29% | 38.04% | 16.79% | 2.16 | 6.97 |
| 2026 | 35 | 0.2043 | 14.44% | 0.9258 | 15.34% | 13.39% | 37.14% | 9.64% | 2.13 | 6.93 |
| **Média ± DP** | — | **0.2105 ± 0.0054** | **15.02% ± 0.64%** | **0.9262 ± 0.0048** | **15.69% ± 0.64%** | **14.23% ± 0.81%** | **36.79% ± 1.46%** | **13.57% ± 3.62%** | **2.11 ± 0.05** | **7.19 ± 0.43** |

## Protocolo oficial FVC no mesmo conjunto de teste (`impostor_mode = fvc`)

Apenas a 1ª impressão de cada dedo é comparada contra a 1ª dos demais (560 pares genuínos e 190 impostores; mesmo τ congelado na validação):

- **EER:** 15.63% ± 1.05% · **AUC:** 0.9185 ± 0.0026 · **FMR (@τ):** 17.37% ± 1.90% · **FNMR (@τ):** 14.23% ± 0.81% · **TAR@FAR=1%:** 35.89% ± 13.70% *(apenas 1,9 falsas aceitações esperadas em 190 impostores)*.
