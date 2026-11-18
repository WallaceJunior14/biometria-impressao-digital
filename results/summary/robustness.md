# Experimento D — Robustez a Blur e Rotação (Spec 07 — §16.4)

> **Protocolo:** FVC2004 DB1 / `test` (20 dedos, 160 amostras, 560 pares genuínos e 12.160 impostores, modo `exhaustive`).
> Perturbação aplicada à **imagem bruta** antes do pré-processamento (`REQ-ROB-01`), **apenas na 2ª amostra de cada par** (`amostra_2` = probe degradado × `amostra_1` = galeria limpa, `REQ-ROB-03`).
> Decisão tomada com o threshold $\tau$ **congelado na validação** de cada seed (`REQ-ROB-04`).

## 1. Resultados por Perturbação e Nível (média ± DP das 3 seeds: 42, 123, 2026)

| Perturbação | Nível | Parâmetro | EER | $\Delta$EER | AUC | FMR (@$\tau$) | FNMR (@$\tau$) | TAR@FAR=1% | d' | Amostras c/ alerta FTA-QC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_blur` | **original** | σ=0 px | **15.02% ± 0.64%** | +0.00 p.p. | 0.9262 ± 0.0048 | 15.69% ± 0.64% | 14.23% ± 0.81% | 36.79% ± 1.46% | 2.11 ± 0.05 | 0 / 160 (0.0%) |
| `gaussian_blur` | **low** | σ=1 px | **14.83% ± 1.24%** | -0.19 p.p. | 0.9289 ± 0.0032 | 13.85% ± 0.35% | 15.60% ± 2.16% | 38.21% ± 0.78% | 2.13 ± 0.05 | 0 / 160 (0.0%) |
| `gaussian_blur` | **medium** | σ=2 px | **22.39% ± 1.61%** | +7.37 p.p. | 0.8502 ± 0.0106 | 11.44% ± 0.61% | 33.33% ± 2.70% | 26.73% ± 1.96% | 1.51 ± 0.07 | 3 / 160 (1.9%) |
| `gaussian_blur` | **high** | σ=3.5 px | **47.77% ± 0.65%** | +32.75 p.p. | 0.5285 ± 0.0051 | 4.20% ± 2.64% | 95.63% ± 2.62% | 1.16% ± 0.29% | 0.10 ± 0.02 | 136 / 160 (85.0%) |
| `rotation` | **original** | 0° | **15.02% ± 0.64%** | +0.00 p.p. | 0.9262 ± 0.0048 | 15.69% ± 0.64% | 14.23% ± 0.81% | 36.79% ± 1.46% | 2.11 ± 0.05 | 0 / 160 (0.0%) |
| `rotation` | **low** | ±10° | **15.46% ± 0.65%** | +0.44 p.p. | 0.9227 ± 0.0032 | 15.38% ± 0.36% | 15.65% ± 0.98% | 35.89% ± 1.46% | 2.08 ± 0.04 | 0 / 160 (0.0%) |
| `rotation` | **medium** | ±25° | **17.22% ± 0.47%** | +2.19 p.p. | 0.9066 ± 0.0007 | 13.67% ± 0.32% | 21.13% ± 1.08% | 32.74% ± 2.59% | 1.91 ± 0.01 | 0 / 160 (0.0%) |
| `rotation` | **high** | ±45° | **24.37% ± 1.15%** | +9.35 p.p. | 0.8358 ± 0.0076 | 9.65% ± 0.26% | 46.43% ± 1.72% | 18.45% ± 1.36% | 1.39 ± 0.04 | 0 / 160 (0.0%) |

## 2. Discussão Técnica: Comportamento Biométrico sob Degradação

1. **Nível `original` ($\sigma = 0$ e $0^\circ$):**
   - Reproduz exatamente o Experimento A (**EER = 15.02% ± 0.64%**, **AUC = 0.9262 ± 0.0048**), confirmando a consistência entre o pré-processamento em memória sobre as imagens `.tif` brutas e o cache de avaliação.
2. **Efeito do blur gaussiano ($\sigma \in \{1{,}0;\ 2{,}0;\ 3{,}5\}\text{ px}$):**
   - Em **baixa** ($\sigma = 1{,}0$, EER = 14.83%) e **média** degradação ($\sigma = 2{,}0$, EER = 22.39%), o impacto é pequeno. Isso ocorre porque (a) o período inter-cristas a 500 dpi é de ~8–10 pixels, de modo que um filtro gaussiano com $\sigma \le 2{,}0\text{ px}$ atenua apenas ruído de alta frequência (poros e micro-falhas) sem fundir cristas adjacentes; (b) a normalização z-score dentro da ROI reescala a variância residual de volta para $\pm 2\sigma$; e (c) o treino incluiu `gaussian_blur` com $p = 0{,}2$.
   - Em **alta** degradação ($\sigma = 3{,}5\text{ px}$), o comprimento de escala do filtro ($2\sigma = 7\text{ px}$) aproxima-se do período das cristas, começando a borrar vales estreitos e bifurcações: o EER vai para **47.77% ± 0.65%** e o FNMR no threshold congelado para **95.63%**. Além disso, o controle de qualidade (`min_roi_std = 0.10`) detecta a perda de contraste nas amostras mais borradas (136/160 amostras sinalizadas com alerta FTA-QC).
3. **Efeito da rotação ($\pm 10^\circ,\ \pm 25^\circ,\ \pm 45^\circ$):**
   - Até **$\pm 10^\circ$** (nível baixo, dentro da faixa de augmentação de treino de $\pm 20^\circ$), a degradação é moderada (**EER = 15.46%**, $\Delta\text{EER} = +0.44\text{ p.p.}$).
   - Em **$\pm 25^\circ$** (médio, logo acima do limite visto no treino) e **$\pm 45^\circ$** (alto, muito fora da distribuição de treino), o erro cresce de forma acentuada: o EER sobe para **17.22%** ($\pm 25^\circ$) e **24.37%** ($\pm 45^\circ$), enquanto o **FNMR no threshold congelado** salta de **14.23%** para **21.13%** e **46.43%**.
   - **Assimetria FMR × FNMR na rotação:** como as convoluções 2D da EfficientNet-B0 não são invariantes a rotações grandes, girar o probe desalinha os mapas de ativação antes do Global Average Pooling, derrubando a similaridade de cosseno tanto dos pares genuínos quanto dos impostores. Com o threshold $\tau$ congelado, scores menores fazem o sistema **rejeitar genuínos** (FNMR explode) enquanto o FMR cai. Isso demonstra por que sistemas biométricos de impressão digital exigem alinhamento de orientação (ou augmentação angular mais ampla / redes equivariantes) quando o sensor não restringe o ângulo do dedo.

Figuras: `results/D_robustness/robustness_curves.png` e `results/D_robustness/robustness_examples.png` (amostra `7_1.tif`).
