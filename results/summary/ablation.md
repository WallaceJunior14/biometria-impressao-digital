# Estudo de Ablação do Pré-processamento (Spec 08 — §16.5)

> Cada variante é **retreinada do zero** com os mesmos hiperparâmetros, divisões e pares da variante `full`,
> aplicando a modificação em **treino, validação e teste** (`REQ-ABL-01`, `REQ-ABL-02`) e avaliando também a
> transferência **cross-dataset FVC2004 → FVC2002** (`REQ-ABL-05`).

## 1. Variantes Avaliadas

- **`full`**: Pipeline completo (ROI variância 16×16 → janela fixa 400 px → z-score ±2σ na ROI → 224×224)
- **`no_normalization`**: Sem normalização de intensidade (`normalization.method = none`; mantém ROI + janela 400 px)

## 2. Desempenho In-Domain — FVC2004 DB1 / `test` (560 gen / 12.160 imp, `exhaustive`)

| Variante | Seeds | Threshold τ (val) | EER | ΔEER (mesmas seeds) | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | d' |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full`** | `42,123,2026` | 0.2105 ± 0.0054 | **15.02% ± 0.64%** | **ref. (0,00 p.p.)** | 0.9262 ± 0.0048 | 15.69% ± 0.64% | 14.23% ± 0.81% | 36.79% ± 1.46% | 2.11 ± 0.05 |
| **`no_normalization`** | `42` | 0.2206 | **12.32%** | **-3.39 p.p.** | 0.9470 | 11.69% | 12.50% | 45.36% | 2.32 |
| *`full` (só seed 42, ref. pareada)* | `42` | 0.2135 | *15.71%* | *ref. seed 42* | 0.9216 | 16.43% | 15.00% | 35.18% | 2.06 |

## 3. Desempenho Cross-Dataset — FVC2004 → FVC2002 DB1 / `full` (2.800 gen / 4.950 imp, `fvc` oficial — REQ-ABL-05)

| Variante | Seeds | Threshold τ (val) | EER | ΔEER (mesmas seeds) | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | d' |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full`** | `42,123,2026` | 0.2105 ± 0.0054 | **16.68% ± 0.76%** | **ref. (0,00 p.p.)** | 0.9126 ± 0.0044 | 20.54% ± 0.70% | 13.67% ± 1.50% | 37.12% ± 2.34% | 1.98 ± 0.04 |
| **`no_normalization`** | `42` | 0.2206 | **15.76%** | **-0.67 p.p.** | 0.9186 | 15.66% | 15.82% | 37.54% | 2.04 |
| *`full` (só seed 42, ref. pareada)* | `42` | 0.2135 | *16.43%* | *ref. seed 42* | 0.9137 | 21.31% | 12.64% | 39.79% | 1.99 |

## 4. Desempenho Cross-Dataset — FVC2004 → FVC2002 DB1 / `test` (560 gen / 12.160 imp, `exhaustive` — REQ-ABL-05)

| Variante | Seeds | Threshold τ (val) | EER | ΔEER (mesmas seeds) | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | d' |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full`** | `42,123,2026` | 0.2105 ± 0.0054 | **15.94% ± 0.60%** | **ref. (0,00 p.p.)** | 0.9148 ± 0.0063 | 20.13% ± 0.61% | 12.32% ± 1.25% | 36.19% ± 3.15% | 1.99 ± 0.07 |
| **`no_normalization`** | `42` | 0.2206 | **17.23%** | **+1.34 p.p.** | 0.9099 | 16.62% | 18.39% | 38.39% | 1.96 |
| *`full` (só seed 42, ref. pareada)* | `42` | 0.2135 | *15.89%* | *ref. seed 42* | 0.9114 | 20.82% | 12.32% | 32.68% | 1.95 |

## 5. Discussão Técnica: Contribuição da Normalização e da ROI

1. **Efeito de remover a normalização de intensidade (`no_normalization` vs. `full`):**
   - **In-domain (FVC2004 DB1 / `test`, seed 42):** $\Delta\text{EER} = -3.39\text{ p.p.}$ (`15.71%` em `full` → `12.32%` em `no_normalization`, AUC `0.9216 → 0.9470`).
   - **Cross-dataset (FVC2004 → FVC2002 DB1, seed 42):** no split de teste exaustivo (20 dedos), `no_normalization` degrada para **17.23%** ($\Delta\text{EER vs full} = +1.34\text{ p.p.}$), sofrendo um salto de **+4.91 p.p.** entre in-domain e cross-dataset (`12.32% → 17.23%`), enquanto o pipeline `full` varia apenas **+0.18 p.p.** (`15.71% → 15.89%`). No set A completo (`full`, modo oficial `fvc`), o EER é de **15.76%** ($\Delta\text{EER} = -0.67\text{ p.p.}$), com excelente equilíbrio entre FMR (`15.66%`) e FNMR (`15.82%`) no threshold congelado ($\tau = 0.2206$).
   - **Interpretação física e de aprendizado (CONST-12 / §29.18):**
     1. *Por que remover a normalização melhorou o EER in-domain?* Na normalização `mean_var` (`preprocessing.py`), apenas os pixels dentro da máscara da ROI são padronizados para média 128 (`z-score` recortado em $\pm 2\sigma$), enquanto o exterior da máscara é preenchido com branco puro (`255`). Isso introduz uma borda de alto contraste artificial (`128 ↔ 255`) exatamente no contorno da máscara da ROI — cuja forma varia com a pressão do dedo a cada captura — e satura valores além de $\pm 2\sigma$. Sem essa etapa (`no_normalization`), o fundo natural claro do sensor óptico (~240–255) transita suavemente para as cristas periféricas, e a combinação de `ColorJitter` (brilho/contraste $\pm 20\%$) no treino com a `BatchNorm` inicial da EfficientNet-B0 já absorve variações globais de intensidade dentro do mesmo sensor.
     2. *Trade-off de generalização entre sensores:* sem a normalização z-score na ROI, a CNN aproveita pistas radiométricas específicas do sensor CrossMatch V300 (FVC2004), atingindo 12.32% in-domain, mas perde quase 5 p.p. ao transferir para o sensor Identix TouchView II (FVC2002 `test`). Já o pipeline `full`, embora mais conservador in-domain, mantém o EER praticamente invariante entre os dois sensores (`15.71%` vs. `15.89%`).
