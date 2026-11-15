# Spec 02 — Controle de Qualidade e Pré-processamento

**Status:** implementada (14/11/2026) · **Constituição:** CONST-04, 11 · **Enunciado:** §6, §7, §14 (FTA)

## Objetivo
Transformar a imagem bruta numa entrada normalizada 3×224×224 seguindo o pipeline mínimo recomendado para impressão digital (**ROI → escala de cinza → normalização → redimensionamento**), precedido de controle de qualidade.

```
bruta → cinza → ROI (variância de blocos) → qualidade/FTA → recorte (janela fixa 400 px) → normalização → resize 224 → 3 canais + ImageNet
```

Implementação: `src/fingerprint/quality.py`, `src/fingerprint/preprocessing.py`, `preprocess.py`. Parâmetros: `config.yaml` (`quality`, `preprocessing`).

## Requisitos

| ID | Requisito | Status |
|---|---|---|
| REQ-QUAL-01 | Calcular por amostra: área de foreground (px), média e desvio da ROI, desvio global. | ✅ |
| REQ-QUAL-02 | FTA se `foreground_px < 20 000` (≈ 51 mm² @ 500 dpi) ou `roi_std < 0,10`. | ✅ |
| REQ-QUAL-03 | Amostras FTA não geram embedding; são listadas e contadas em `results/quality/<variante>/<db>_summary.json`. | ✅ |
| REQ-PRE-01 | Escala de cinza uint8 (leitura via `imdecode`, robusta a caminhos com acento). | ✅ |
| REQ-PRE-02 | ROI por variância de blocos 16×16 (bloco com desvio > 0,08 e média < 0,97), fechamento/abertura, maior componente conexo, preenchimento, contorno suavizado, margem de 8 px. | ✅ |
| REQ-PRE-03 | Normalização `mean_var` (z-score com estatísticas da ROI, corte em ±2σ → [0,255]); alternativas `clahe` e `none`. Fora da ROI → branco antes de normalizar. | ✅ |
| REQ-PRE-04 | Recorte quadrado de **400 px** centrado no centroide da ROI (com padding branco) → resize 224×224 (INTER_AREA) → 3 canais + normalização ImageNet (`to_model_input`). | ✅ |
| REQ-PRE-05 | Pipeline determinístico; augmentação só no treino. | ✅ |
| REQ-PRE-06 | Cache em `cache/processed/<variante>/<db>/<amostra>.png` + `params.json` (hash dos parâmetros). | ✅ |
| REQ-PRE-07 | Figura `paper/figures/pipeline_<db>.png` (bruta+ROI, máscara, recorte, normalizada, final) para 3 amostras de treino. | ✅ |
| REQ-PRE-08 | `results/quality/<variante>/<db>_quality.csv` com as medidas de todas as amostras. | ✅ |

## Critérios de aceite
`tests/test_preprocessing.py` (16 testes, dígitos sintéticos):
- [x] Saída uint8 224×224 → float32 3×224×224 sem NaN, nas duas resoluções (640×480 e 388×374).
- [x] Determinismo.
- [x] ROI cobre > 98% do dedo, com precisão > 70% (a margem é intencional); ignora manchas isoladas.
- [x] **Escala física preservada:** o período das cristas na entrada da CNN é igual (±8%) para dedos pequenos e grandes e para os dois sensores; com `bbox` ele varia > 20%.
- [x] A normalização iguala média e contraste de uma captura com 60% menos contraste; sem normalização a diferença persiste.
- [x] FTA para imagem vazia, captura parcial minúscula e baixo contraste; digital boa não é FTA.
- [x] Todas as variantes de ablação (`full`, `no_normalization`, `no_roi`, `bbox_crop`) executam.
- [x] Figuras do pipeline geradas para as duas bases.
- [x] Taxa de FTA reportada por base.

## Resultados nos dados reais (variante `full`)

| Base | Amostras | FTA | Área ROI (px), mín / mediana | `roi_std`, mín / mediana | Tempo |
|---|---|---|---|---|---|
| FVC2004 DB1 | 880 | **0 (0%)** | 33 202 / 89 731 | 0,113 / 0,297 | ~13 s |
| FVC2002 DB1 | 880 | **0 (0%)** | 33 158 / 80 701 | 0,126 / 0,273 | ~7 s |

FTA = 0% é esperado: as bases FVC foram coletadas sob supervisão e todas as imagens publicadas foram aceitas pelos organizadores. Os limiares de FTA servem principalmente ao Experimento D (robustez), em que capturas degradadas podem cair abaixo deles.

## Decisões
- **D-03:** O mesmo pipeline e os mesmos parâmetros valem para as duas bases (nada é ajustado para a base de destino, para não contaminar o cross-dataset).
- **D-04:** Sem realce por Gabor nem extração de minúcias: a CNN aprende a representação. Isso fica como comparação futura.
- **D-05 (janela fixa × bbox):** As duas bases têm 500 dpi, mas na FVC2004 o dedo ocupa uma fração pequena de 640×480, enquanto na FVC2002 preenche quase toda a imagem de 388×374. Recortar pela caixa da ROI e redimensionar faria a distância entre cristas variar com o tamanho do dedo, mudando a escala entre amostras e entre bases. A janela fixa de 400 px (≈ 20 mm) preserva a escala física: período de cristas ≈ 9 px → ≈ 5 px na entrada 224. A variante `bbox_crop` fica disponível como ablação extra.
- **D-06 (fundo):** Pixels fora da ROI viram branco antes de normalizar, e a normalização é aplicada ao recorte inteiro com as estatísticas da ROI (Hong et al., 1998). Testamos duas alternativas e descartamos ambas: (a) fundo cinza fixo (128) e (b) fundo branco fixo após normalizar. As duas criam uma borda artificial com o formato da máscara, que a CNN poderia usar como atalho. O custo da escolha é que o tom do fundo varia um pouco entre imagens; isso é compensado por jitter de brilho/contraste no treino (REQ-TRN-02).
- **D-07:** Corte do z-score em ±2σ (não ±3σ): a distribuição cristas/vales é bimodal e cabe em ±2σ, usando melhor a faixa dinâmica.
- **Pendente:** combinar com a Dupla 3 os parâmetros de ROI e normalização (CONST-11). Divergências vão para esta seção.
