# Spec 02 — Controle de Qualidade e Pré-processamento

**Status:** rascunho · **Constituição:** CONST-04, 11 · **Enunciado:** §6, §7, §14 (FTA)

## Objetivo
Transformar a imagem bruta em um tensor normalizado 3×224×224, seguindo o pipeline mínimo recomendado para impressão digital (**ROI → escala de cinza → normalização → redimensionamento**), precedido de controle de qualidade.

```
dado bruto → controle de qualidade → cinza → ROI (segmentação) → normalização → resize → tensor
```

## Requisitos

| ID | Requisito |
|---|---|
| REQ-QUAL-01 | Calcular por amostra: desvio-padrão global e fração de foreground após segmentação. |
| REQ-QUAL-02 | Marcar como **falha de aquisição (FTA)** a amostra com `std < min_global_std` ou `foreground_ratio < min_foreground_ratio` (limiares no `config.yaml`, calibrados só com dados de treino). |
| REQ-QUAL-03 | Amostras FTA não geram embedding; os pares que as envolvem são contados e reportados como FTA em `metrics.json` (não são descartados silenciosamente). |
| REQ-PRE-01 | Converter para escala de cinza 8 bits. |
| REQ-PRE-02 | Segmentar a ROI por variância de blocos (bloco 16 px), com morfologia de fechamento/abertura, e recortar a *bounding box* com margem configurável. |
| REQ-PRE-03 | Normalizar intensidade com `mean_var` (média 0, desvio 1 dentro da ROI); alternativas `clahe` e `none` selecionáveis por config (ablação). |
| REQ-PRE-04 | Fazer *padding* para quadrado (mantendo proporção) e redimensionar para 224×224; replicar em 3 canais. |
| REQ-PRE-05 | Pipeline determinístico (sem aleatoriedade); augmentações ficam só no treino (spec 03). |
| REQ-PRE-06 | Salvar cache opcional das imagens pré-processadas em `cache/processed/` para acelerar treino. |
| REQ-PRE-07 | Gerar figura `paper/figures/pipeline_<db>.png` com uma amostra em cada etapa (bruto, máscara ROI, recorte, normalizado, final) para artigo e apresentação. |
| REQ-PRE-08 | Gerar `results/quality/<db>_quality.csv` com as medidas de qualidade de todas as amostras. |

## Critérios de aceite
- [ ] Saída sempre `float32` 3×224×224, sem NaN.
- [ ] Mesma entrada → mesma saída (teste automatizado).
- [ ] Funciona nas duas resoluções (640×480 e 388×374).
- [ ] Figura do pipeline gerada para as duas bases.
- [ ] Taxa de FTA reportada por base.

## Decisões
- **D-03:** O mesmo pipeline e parâmetros são aplicados às duas bases (nenhum ajuste específico para a base de destino, para não contaminar o cross-dataset).
- **D-04:** Não usamos realce por filtro de Gabor nem extração de minúcias. A ideia é a CNN aprender a representação; isso fica como comparação futura.
- **Pendente:** combinar com a Dupla 3 os parâmetros de ROI e normalização (CONST-11). Divergências vão para esta seção.
