# Experimentos B e C — Avaliação Cross-Dataset e Matriz 2×2 (Spec 06)

> Modelo treinado na **FVC2004 DB1** (EfficientNet-B0 + ArcFace), **congelado** (`model.eval()`, `torch.no_grad()`, sem fine-tuning e sem recalcular parâmetros do pré-processamento ou o threshold $\tau$) e avaliado diretamente na **FVC2002 DB1**.

## 1. Matriz 2 CNNs × 2 Datasets (REQ-CROSS-06 — §16.2)

| Equipe / CNN (origem do treino) | FVC2004 DB1 (CrossMatch V300) | FVC2002 DB1 (Identix TouchView II) |
|---|---|---|
| **Dupla 4 — EfficientNet-B0 + ArcFace** *(treino: FVC2004 DB1, 3 seeds)* | **In-domain (`test`, 20 dedos):**<br>EER **15.02% ± 0.64%** · AUC **0.9262 ± 0.0048** (exhaustive)<br>EER **15.63% ± 1.05%** · AUC **0.9185 ± 0.0026** (fvc oficial) | **Cross-dataset (`full` set A, 100 dedos):**<br>EER **16.68% ± 0.76%** · AUC **0.9126 ± 0.0044** (fvc oficial, 7.750 pares)<br>**Cross-dataset (`test`, 20 dedos):**<br>EER **15.94% ± 0.60%** · AUC **0.9148 ± 0.0063** (exhaustive)<br>EER **18.22% ± 1.47%** · AUC **0.8992 ± 0.0074** (fvc oficial) |
| **Dupla 3 — CNN parceira** *(treino: FVC2002 DB1)* | *A preencher com o `metrics.json` da Dupla 3 (cross-dataset FVC2002 → FVC2004)* | *A preencher com o `metrics.json` da Dupla 3 (in-domain FVC2002 `test`)* |

## 2. Dois Cenários de Decisão: $\tau$ Congelado da Origem vs. EER de Referência (REQ-CROSS-03)

| Conjunto / Protocolo | Pares (gen / imp) | $\tau_{\text{origem}}$ (FVC2004 val) | FMR (@$\tau_{\text{origem}}$) | FNMR (@$\tau_{\text{origem}}$) | $\tau_{\text{EER destino}}$ *(só ref.)* | EER destino | AUC | TAR@FAR=1% | $\Delta$EER vs. FVC2004 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FVC2004 DB1 / `test`** *(in-domain, `exhaustive`)* | 560 / 12.160 | 0.2105 ± 0.0054 | 15.69% ± 0.64% | 14.23% ± 0.81% | 0.2165 ± 0.0040 | **15.02% ± 0.64%** | **0.9262 ± 0.0048** | 36.79% ± 1.46% | ref. (0,00 p.p.) |
| **FVC2004 DB1 / `test`** *(in-domain, `fvc`)* | 560 / 190 | 0.2105 ± 0.0054 | 17.37% ± 1.90% | 14.23% ± 0.81% | 0.2265 ± 0.0103 | **15.63% ± 1.05%** | **0.9185 ± 0.0026** | 35.89% ± 13.70% | ref. `fvc` (0,00 p.p.) |
| **FVC2002 DB1 / `full`** *(cross-dataset, `fvc` oficial)* | 2.800 / 4.950 | 0.2105 ± 0.0054 | 20.54% ± 0.70% | 13.67% ± 1.50% | 0.2404 ± 0.0123 | **16.68% ± 0.76%** | **0.9126 ± 0.0044** | 37.12% ± 2.34% | +1.66 p.p. (+1.05 p.p. vs `fvc`) |
| **FVC2002 DB1 / `test`** *(cross-dataset, `exhaustive`, 20 dedos)* | 560 / 12.160 | 0.2105 ± 0.0054 | 20.13% ± 0.61% | 12.32% ± 1.25% | 0.2451 ± 0.0116 | **15.94% ± 0.60%** | **0.9148 ± 0.0063** | 36.19% ± 3.15% | +0.92 p.p. |
| **FVC2002 DB1 / `test`** *(cross-dataset, `fvc`, 20 dedos)* | 560 / 190 | 0.2105 ± 0.0054 | 23.16% ± 1.90% | 12.32% ± 1.25% | 0.2612 ± 0.0110 | **18.22% ± 1.47%** | **0.8992 ± 0.0074** | 33.27% ± 3.22% | +2.59 p.p. vs `fvc` |

## 3. Discussão Técnica: Queda de Desempenho ($\Delta$EER) e Deslocamento de Threshold ($\Delta\tau$)

1. **Pequena degradação intrínseca de separabilidade ($\Delta\text{EER} \approx +0{,}9\text{ a }+1{,}7\text{ p.p.}$):**
   - No protocolo exaustivo sobre o split de teste de 20 dedos, o EER passa de **15,02% ± 0,64%** (FVC2004) para **15,94% ± 0,60%** (FVC2002, $\Delta\text{EER} = +0{,}92\text{ p.p.}$). No set A completo da FVC2002 (7.750 pares oficiais FVC), o EER é **16,68% ± 0,76%** ($+1{,}05\text{ p.p.}$ em relação ao modo `fvc` da FVC2004, que é 15,63%).
   - Essa manutenção de desempenho entre bases coletadas com sensores ópticos diferentes (CrossMatch V300 na FVC2004 vs. Identix TouchView II na FVC2002) deve-se a duas escolhas do pré-processamento (Spec 02): (a) o **recorte em janela fixa de 400×400 px** centrada na ROI, que preserva a escala física das cristas e vales porque ambas as bases têm 500 dpi; e (b) a **normalização z-score restrita à máscara da ROI**, que remove diferenças de brilho médio e contraste de fundo entre os dois sensores.
   - Além disso, a FVC2004 DB1 foi coletada com distorções elásticas e variações de pressão deliberadamente severas; treinar nela força o backbone a aprender representações mais tolerantes que transferem bem para a FVC2002 DB1.
2. **Deslocamento positivo dos scores e efeito no threshold congelado ($\tau_{\text{origem}} = 0{,}2105$ vs. $\tau_{\text{EER destino}} = 0{,}2474$):**
   - Na FVC2004 (`test`), as médias dos scores são $\mu_{\text{gen}} = 0.4136$ e $\mu_{\text{imp}} = 0.0386$. Na FVC2002 (`full`), ambas sobem para $\mu_{\text{gen}} = 0.4484$ e $\mu_{\text{imp}} = 0.0627$.
   - **Causa geométrica (área de captura):** as imagens da FVC2004 têm 640×480 px (maiores que a janela de 400×400 px), enquanto as da FVC2002 têm **388×374 px** (ligeiramente menores que 400×400 px), recebendo uma estreita moldura de padding constante nas bordas ao serem centradas na janela de 400 px. Essa característica espacial compartilhada aumenta levemente a similaridade de cosseno basal entre quaisquer duas amostras da FVC2002.
   - **Consequência operacional:** como o limiar de decisão é congelado na validação da FVC2004 ($\tau = 0.2105$), aplicá-lo sem recalibração na FVC2002 opera abaixo do ponto de EER da base de destino ($\tau_{\text{EER destino}} = 0.2404$), reduzindo a falsa rejeição (**FNMR = 13.67% ± 1.50%**), mas elevando a falsa aceitação (**FMR = 20.54% ± 0.70%**). Isso ilustra na prática por que a calibração de threshold é sensível à mudança de sensor mesmo quando o extrator de embeddings generaliza bem em termos de EER/AUC.
