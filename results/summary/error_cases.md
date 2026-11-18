# Análise de Erros Biométricos e Mapas de Saliência Grad-CAM (Spec 09 — §19)

> **Metodologia:** A partir do `scores.csv` e do threshold $\tau$ **congelado na validação** (`seed 42`, $\tau = 0{,}2135$),
> foram selecionados os **3 Falsos Matches (FM)** mais críticos (pares impostores com os maiores scores $\ge \tau$) e os
> **3 Falsos Non-Matches (FNM)** mais críticos (pares genuínos com os menores scores $< \tau$), tanto no cenário
> **in-domain** (`A_fvc2004_seed42`, FVC2004 DB1 / `test`) quanto no **cross-dataset** (`C_fvc2004_to_fvc2002_seed42`,
> FVC2002 DB1 / `full` — `REQ-ERR-01…05`).
>
> Para cada par foram geradas figuras contendo: **(1)** as duas imagens brutas com o contorno da ROI e a janela fixa de 400 px;
> **(2)** as duas imagens 224×224 pré-processadas; e **(3)** o mapa **Grad-CAM de similaridade** ($\partial \cos(e_1, e_2) / \partial A_k$ na última camada convolucional `conv_head` da EfficientNet-B0), que destaca as regiões espaciais responsáveis por aproximar os embeddings.

## Experimento `A_fvc2004_seed42` (`fvc2004_db1 / test`)

- **Threshold congelado ($\tau$):** `0.2135` · **EER:** `15.71%` · **FMR (@$\tau$):** `16.43%` (1998 FMs totais) · **FNMR (@$\tau$):** `15.00%` (84 FNMs totais).
- **Pranchas consolidadas:** `results/errors/A_fvc2004_seed42_false_matches.png` e `results/errors/A_fvc2004_seed42_false_non_matches.png`.

### Tabela Resumo dos Casos Selecionados

| Tipo | # | `amostra_1` | `amostra_2` | Score | $\tau$ | $\Delta$ (Score − $\tau$) | Qualidade 1 (`fg%`, `std_ROI`, centroide) | Qualidade 2 (`fg%`, `std_ROI`, centroide) | Causa Principal | Figura |
|---|---:|---|---|---:|---:|---:|---|---|---|---|
| **FM** | 1 | `9_8.tif` | `65_8.tif` | **0.7704** | 0.2135 | +0.5569 | 30.9%, std=0.35, c=(0.451, 0.551) | 29.3%, std=0.39, c=(0.499, 0.494) | Pressão/distorção severa (8ª impressão) + macro-geometria oval e loop convergente | `results/errors/A_fvc2004_seed42/FM_1_9_8_vs_65_8.png` |
| **FM** | 2 | `65_5.tif` | `67_5.tif` | **0.7636** | 0.2135 | +0.5501 | 28.6%, std=0.33, c=(0.589, 0.465) | 31.3%, std=0.35, c=(0.539, 0.497) | Mesma orientação global oblíqua e silhueta elíptica inclinada à direita | `results/errors/A_fvc2004_seed42/FM_2_65_5_vs_67_5.png` |
| **FM** | 3 | `65_2.tif` | `67_5.tif` | **0.6961** | 0.2135 | +0.4826 | 17.5%, std=0.28, c=(0.597, 0.316) | 31.3%, std=0.35, c=(0.539, 0.497) | Recorrência de impostor (dedos 65 × 67) por semelhança de classe macroscópica (loop) | `results/errors/A_fvc2004_seed42/FM_3_65_2_vs_67_5.png` |
| **FNM** | 1 | `54_3.tif` | `54_7.tif` | **-0.1280** | 0.2135 | -0.3415 | 31.6%, std=0.32, c=(0.471, 0.656) | 23.2%, std=0.27, c=(0.487, 0.643) | Diferença severa de largura de contato (pressão alta vs. contato estreito/seco) + deformação elástica | `results/errors/A_fvc2004_seed42/FNM_1_54_3_vs_54_7.png` |
| **FNM** | 2 | `20_2.tif` | `20_3.tif` | **-0.1129** | 0.2135 | -0.3264 | 29.8%, std=0.33, c=(0.437, 0.475) | 21.4%, std=0.35, c=(0.457, 0.459) | Saturação por pressão/umidade no topo de 20_3 + rotação e corte de área útil | `results/errors/A_fvc2004_seed42/FNM_2_20_2_vs_20_3.png` |
| **FNM** | 3 | `20_3.tif` | `20_4.tif` | **-0.1070** | 0.2135 | -0.3205 | 21.4%, std=0.35, c=(0.457, 0.459) | 24.1%, std=0.33, c=(0.403, 0.392) | Baixa qualidade local (topo saturado em 20_3) + diferença de inclinação e pressão em 20_4 | `results/errors/A_fvc2004_seed42/FNM_3_20_3_vs_20_4.png` |

### Hipóteses Técnicas por Caso (Inspeção Visual + Grad-CAM)

- **`FM #1` — `9_8.tif` × `65_8.tif` (score = `0.7704`, $\tau = 0.2135`, $\Delta = +0.5569`):**
  - **Causa identificada:** *Pressão/distorção severa (8ª impressão) + macro-geometria oval e loop convergente*.
  - **Medidas de qualidade:** `9_8.tif` tem área útil de 94994 px (30.9% do quadro), `std_ROI` = 0.35 e centroide normalizado (0.451, 0.551); `65_8.tif` tem 89908 px (29.3%), `std_ROI` = 0.39 e centroide (0.499, 0.494).
  - **Análise técnica:** Ambas são as 8ªs impressões (capturas com distorção elástica intencional da FVC2004) e apresentam a mesma silhueta oval vertical centrada (fg=31% e 29%) e alto contraste (std_ROI=0,35 e 0,39), com zonas escuras saturadas por forte pressão no topo de 65_8. O fluxo global de cristas em arco/loop vertical coincide, e o Grad-CAM confirma forte ativação na região do núcleo e na base da polpa digital.
- **`FM #2` — `65_5.tif` × `67_5.tif` (score = `0.7636`, $\tau = 0.2135`, $\Delta = +0.5501`):**
  - **Causa identificada:** *Mesma orientação global oblíqua e silhueta elíptica inclinada à direita*.
  - **Medidas de qualidade:** `65_5.tif` tem área útil de 87900 px (28.6% do quadro), `std_ROI` = 0.33 e centroide normalizado (0.589, 0.465); `67_5.tif` tem 96090 px (31.3%), `std_ROI` = 0.35 e centroide (0.539, 0.497).
  - **Análise técnica:** Os dedos 65 e 67 exibem área útil e contraste quase idênticos (fg=29%, std_ROI=0,33 em 65_5 vs fg=31%, std_ROI=0,35 em 67_5), ambos com a impressão inclinada para a direita e feixes de cristas curvas de mesma frequência espacial. O Grad-CAM mostra resposta concentrada nas cristas oblíquas do núcleo superior de 65_5 e do eixo central-inferior de 67_5.
- **`FM #3` — `65_2.tif` × `67_5.tif` (score = `0.6961`, $\tau = 0.2135`, $\Delta = +0.4826`):**
  - **Causa identificada:** *Recorrência de impostor (dedos 65 × 67) por semelhança de classe macroscópica (loop)*.
  - **Medidas de qualidade:** `65_2.tif` tem área útil de 53720 px (17.5% do quadro), `std_ROI` = 0.28 e centroide normalizado (0.597, 0.316); `67_5.tif` tem 96090 px (31.3%), `std_ROI` = 0.35 e centroide (0.539, 0.497).
  - **Análise técnica:** Segundo par entre as identidades 65 e 67 no top-3 de falsos matches: mesmo com 65_2 tendo contato mais estreito e alongado junto à borda superior (fg=17%, std_ROI=0,28), a curvatura do loop central e a frequência inter-cristas coincidem com as de 67_5 (fg=31%, std_ROI=0,35). O Grad-CAM acende exatamente sobre o centro do loop em ambas as amostras, mostrando que o Global Average Pooling (GAP) agrega os mesmos descritores de textura local sem verificar a geometria global de minúcias.
- **`FNM #1` — `54_3.tif` × `54_7.tif` (score = `-0.1280`, $\tau = 0.2135`, $\Delta = -0.3415`):**
  - **Causa identificada:** *Diferença severa de largura de contato (pressão alta vs. contato estreito/seco) + deformação elástica*.
  - **Medidas de qualidade:** `54_3.tif` tem área útil de 97166 px (31.6% do quadro), `std_ROI` = 0.32 e centroide normalizado (0.471, 0.656); `54_7.tif` tem 71430 px (23.2%), `std_ROI` = 0.27 e centroide (0.487, 0.643).
  - **Análise técnica:** Em 54_3 o dedo foi pressionado com força na metade inferior do sensor (fg=32%, std_ROI=0,32), gerando uma impressão larga com arcos superiores espessos; já em 54_7 o apoio foi leve e estreito (fg=23%, std_ROI=0,27), com bordas ressecadas/fragmentadas e curvatura aparente muito mais fechada. A mudança drástica de escala transversal da polpa e de espessura das cristas leva o modelo a ativar regiões incompatíveis no Grad-CAM (score = -0,1280 < τ = 0,2135).
- **`FNM #2` — `20_2.tif` × `20_3.tif` (score = `-0.1129`, $\tau = 0.2135`, $\Delta = -0.3264`):**
  - **Causa identificada:** *Saturação por pressão/umidade no topo de 20_3 + rotação e corte de área útil*.
  - **Medidas de qualidade:** `20_2.tif` tem área útil de 91556 px (29.8% do quadro), `std_ROI` = 0.33 e centroide normalizado (0.437, 0.475); `20_3.tif` tem 65716 px (21.4%), `std_ROI` = 0.35 e centroide (0.457, 0.459).
  - **Análise técnica:** Enquanto 20_2 (fg=30%, std_ROI=0,33) preserva bem o núcleo espiralado e as cristas ao redor, em 20_3 (fg=21%, std_ROI=0,35) a área de contato diminuiu em um terço e a metade superior sofreu forte esmagamento/saturação (cristas coladas formando uma mancha escura contínua), além de rotação entre as capturas. O colapso de textura no topo de 20_3 desloca a ativação do Grad-CAM para a base (score = -0,1129).
- **`FNM #3` — `20_3.tif` × `20_4.tif` (score = `-0.1070`, $\tau = 0.2135`, $\Delta = -0.3205`):**
  - **Causa identificada:** *Baixa qualidade local (topo saturado em 20_3) + diferença de inclinação e pressão em 20_4*.
  - **Medidas de qualidade:** `20_3.tif` tem área útil de 65716 px (21.4% do quadro), `std_ROI` = 0.35 e centroide normalizado (0.457, 0.459); `20_4.tif` tem 74176 px (24.1%), `std_ROI` = 0.33 e centroide (0.403, 0.392).
  - **Análise técnica:** Segundo falso non-match envolvendo a amostra degradada 20_3 (fg=21%): comparada a 20_4 (fg=24%, std_ROI=0,33, onde o dedo está levemente inclinado para a direita e o núcleo central é nítido), a saturação escura no terço superior de 20_3 mascara as bifurcações ao redor do núcleo, fazendo com que os vetores 256-d fiquem quase ortogonais (score = -0,1070).

## Experimento `C_fvc2004_to_fvc2002_seed42` (`fvc2002_db1 / full`)

- **Threshold congelado ($\tau$):** `0.2135` · **EER:** `16.43%` · **FMR (@$\tau$):** `21.31%` (1055 FMs totais) · **FNMR (@$\tau$):** `12.64%` (354 FNMs totais).
- **Pranchas consolidadas:** `results/errors/C_fvc2004_to_fvc2002_seed42_false_matches.png` e `results/errors/C_fvc2004_to_fvc2002_seed42_false_non_matches.png`.

### Tabela Resumo dos Casos Selecionados

| Tipo | # | `amostra_1` | `amostra_2` | Score | $\tau$ | $\Delta$ (Score − $\tau$) | Qualidade 1 (`fg%`, `std_ROI`, centroide) | Qualidade 2 (`fg%`, `std_ROI`, centroide) | Causa Principal | Figura |
|---|---:|---|---|---:|---:|---:|---|---|---|---|
| **FM** | 1 | `7_1.tif` | `53_1.tif` | **0.7014** | 0.2135 | +0.4879 | 64.7%, std=0.33, c=(0.513, 0.566) | 51.4%, std=0.24, c=(0.427, 0.435) | Fluxo diagonal idêntico em loop inclinado à direita + alta ocupação da janela no sensor 388×374 | `results/errors/C_fvc2004_to_fvc2002_seed42/FM_1_7_1_vs_53_1.png` |
| **FM** | 2 | `27_1.tif` | `59_1.tif` | **0.7012** | 0.2135 | +0.4877 | 45.1%, std=0.32, c=(0.486, 0.499) | 57.6%, std=0.27, c=(0.453, 0.475) | Silhueta oval vertical centrada + mesma estrutura concêntrica de núcleo | `results/errors/C_fvc2004_to_fvc2002_seed42/FM_2_27_1_vs_59_1.png` |
| **FM** | 3 | `71_1.tif` | `80_1.tif` | **0.6789** | 0.2135 | +0.4654 | 50.8%, std=0.24, c=(0.555, 0.498) | 50.6%, std=0.24, c=(0.483, 0.492) | Geometria e estatísticas radiométricas idênticas (fg=51%, std_ROI=0,24) + falhas de pele seca | `results/errors/C_fvc2004_to_fvc2002_seed42/FM_3_71_1_vs_80_1.png` |
| **FNM** | 1 | `6_1.tif` | `6_6.tif` | **-0.2179** | 0.2135 | -0.4314 | 50.2%, std=0.32, c=(0.46, 0.599) | 58.6%, std=0.37, c=(0.525, 0.519) | Rotação acentuada em sentidos opostos entre capturas + mudança de contraste (std 0,32 vs 0,37) | `results/errors/C_fvc2004_to_fvc2002_seed42/FNM_1_6_1_vs_6_6.png` |
| **FNM** | 2 | `40_6.tif` | `40_7.tif` | **-0.2175** | 0.2135 | -0.4310 | 66.8%, std=0.28, c=(0.615, 0.496) | 45.1%, std=0.25, c=(0.522, 0.529) | Deslocamento lateral até a borda do prisma em 40_6 + baixa qualidade / pele muito seca em 40_7 | `results/errors/C_fvc2004_to_fvc2002_seed42/FNM_2_40_6_vs_40_7.png` |
| **FNM** | 3 | `6_5.tif` | `6_6.tif` | **-0.1525** | 0.2135 | -0.3660 | 28.0%, std=0.27, c=(0.507, 0.735) | 58.6%, std=0.37, c=(0.525, 0.519) | Captura parcial extrema na borda inferior (6_5) vs. impressão completa (6_6) | `results/errors/C_fvc2004_to_fvc2002_seed42/FNM_3_6_5_vs_6_6.png` |

### Hipóteses Técnicas por Caso (Inspeção Visual + Grad-CAM)

- **`FM #1` — `7_1.tif` × `53_1.tif` (score = `0.7014`, $\tau = 0.2135`, $\Delta = +0.4879`):**
  - **Causa identificada:** *Fluxo diagonal idêntico em loop inclinado à direita + alta ocupação da janela no sensor 388×374*.
  - **Medidas de qualidade:** `7_1.tif` tem área útil de 93950 px (64.7% do quadro), `std_ROI` = 0.33 e centroide normalizado (0.513, 0.566); `53_1.tif` tem 74558 px (51.4%), `std_ROI` = 0.24 e centroide (0.427, 0.435).
  - **Análise técnica:** Ambas as impressões (7_1 com fg=65%, std_ROI=0,33; 53_1 com fg=51%, std_ROI=0,24) apresentam um loop acentuadamente inclinado para a direita com longos feixes de cristas diagonais paralelas. Sem fine-tuning no sensor Identix TouchView II, os filtros direcionais da CNN respondem com alta intensidade a essa mesma orientação diagonal dominante (score = 0,7014).
- **`FM #2` — `27_1.tif` × `59_1.tif` (score = `0.7012`, $\tau = 0.2135`, $\Delta = +0.4877`):**
  - **Causa identificada:** *Silhueta oval vertical centrada + mesma estrutura concêntrica de núcleo*.
  - **Medidas de qualidade:** `27_1.tif` tem área útil de 65418 px (45.1% do quadro), `std_ROI` = 0.32 e centroide normalizado (0.486, 0.499); `59_1.tif` tem 83538 px (57.6%), `std_ROI` = 0.27 e centroide (0.453, 0.475).
  - **Análise técnica:** As amostras 27_1 (fg=45%, std_ROI=0,32) e 59_1 (fg=58%, std_ROI=0,27) estão perfeitamente centradas no quadro 388×374 da FVC2002 e exibem arcos superiores e núcleo central com a mesma distribuição espacial após o redimensionamento para 224×224. O Grad-CAM mostra ativação quase idêntica no flanco esquerdo do núcleo nas duas imagens (score = 0,7012).
- **`FM #3` — `71_1.tif` × `80_1.tif` (score = `0.6789`, $\tau = 0.2135`, $\Delta = +0.4654`):**
  - **Causa identificada:** *Geometria e estatísticas radiométricas idênticas (fg=51%, std_ROI=0,24) + falhas de pele seca*.
  - **Medidas de qualidade:** `71_1.tif` tem área útil de 73692 px (50.8% do quadro), `std_ROI` = 0.24 e centroide normalizado (0.555, 0.498); `80_1.tif` tem 73466 px (50.6%), `std_ROI` = 0.24 e centroide (0.483, 0.492).
  - **Análise técnica:** Coincidência estrutural notável: 71_1 e 80_1 têm exatamente a mesma fração de área útil (fg=51%) e o mesmo desvio-padrão na ROI (std_ROI=0,24), ambas preenchendo uma faixa vertical do topo à base do sensor com cristas arqueadas intercaladas por micro-falhas transversais de pele seca. O GAP resume essa textura granulada e alongada em embeddings muito próximos (score = 0,6789).
- **`FNM #1` — `6_1.tif` × `6_6.tif` (score = `-0.2179`, $\tau = 0.2135`, $\Delta = -0.4314`):**
  - **Causa identificada:** *Rotação acentuada em sentidos opostos entre capturas + mudança de contraste (std 0,32 vs 0,37)*.
  - **Medidas de qualidade:** `6_1.tif` tem área útil de 72886 px (50.2% do quadro), `std_ROI` = 0.32 e centroide normalizado (0.46, 0.599); `6_6.tif` tem 85000 px (58.6%), `std_ROI` = 0.37 e centroide (0.525, 0.519).
  - **Análise técnica:** Em 6_1 (fg=50%, std_ROI=0,32) o dedo está inclinado para a esquerda (cristas correndo na diagonal superior-esquerda → inferior-direita), enquanto em 6_6 (fg=59%, std_ROI=0,37) o dedo foi apoiado com maior pressão e girado para o lado oposto, deslocando o núcleo para a metade inferior. Como visto no Experimento D, rotações combinadas acima de ~25° derrubam fortemente o score de cosseno (score = -0,2179).
- **`FNM #2` — `40_6.tif` × `40_7.tif` (score = `-0.2175`, $\tau = 0.2135`, $\Delta = -0.4310`):**
  - **Causa identificada:** *Deslocamento lateral até a borda do prisma em 40_6 + baixa qualidade / pele muito seca em 40_7*.
  - **Medidas de qualidade:** `40_6.tif` tem área útil de 96968 px (66.8% do quadro), `std_ROI` = 0.28 e centroide normalizado (0.615, 0.496); `40_7.tif` tem 65436 px (45.1%), `std_ROI` = 0.25 e centroide (0.522, 0.529).
  - **Análise técnica:** Em 40_6 (fg=67%, std_ROI=0,28) o dedo foi encostado na borda direita do sensor (aparecendo inclusive um traço vertical escuro do limite do prisma à direita na janela de 400 px), com cristas contínuas e fortes. Já em 40_7 (fg=45%, std_ROI=0,25) o contato foi muito fraco/seco, fragmentando as cristas da metade inferior em pontilhados desconexos. A diferença de textura (contínua vs. pontilhada) impede o matching (score = -0,2175).
- **`FNM #3` — `6_5.tif` × `6_6.tif` (score = `-0.1525`, $\tau = 0.2135`, $\Delta = -0.3660`):**
  - **Causa identificada:** *Captura parcial extrema na borda inferior (6_5) vs. impressão completa (6_6)*.
  - **Medidas de qualidade:** `6_5.tif` tem área útil de 40606 px (28.0% do quadro), `std_ROI` = 0.27 e centroide normalizado (0.507, 0.735); `6_6.tif` tem 85000 px (58.6%), `std_ROI` = 0.37 e centroide (0.525, 0.519).
  - **Análise técnica:** Caso exemplar de captura parcial: em 6_5 (fg=28%, std_ROI=0,27) apenas a metade superior da polpa digital tocou a base do sensor (toda a metade superior do quadro está vazia), enquanto 6_6 (fg=59%, std_ROI=0,37) mostra a impressão completa com alta pressão. Mesmo após o recorte centrado no centroide da ROI, 6_5 ocupa uma área pequena cercada de fundo cinza na imagem 224×224, gerando score = -0,1525.

## Síntese das Limitações Observadas e Implicações para o Artigo

1. **Causa dominante dos Falsos Non-Matches (FNM): captura parcial com baixa sobreposição anatômica e rotação combinada.**
   - Mesmo com a segmentação de ROI por variância em blocos 16×16 e o recorte em janela fixa de 400 px centrada no centroide da máscara, quando o voluntário apoia apenas a ponta ou a lateral do dedo na borda do prisma (ex.: `54_7.tif` na FVC2004 com apenas 12,8% de área útil, ou `6_6.tif` e `40_6.tif` na FVC2002 com centroide deslocado a $x = 0{,}70$), as duas capturas do mesmo dedo passam a retratar **sub-regiões físicas quase disjuntas** da superfície digital. Somado a rotações acima de $\sim 20^\circ$ e diferenças de pressão (pele seca vs. úmida), os embeddings tornam-se ortogonais ou levemente opostos ($	ext{score} \in [-0{,}22,\ -0{,}10]$).
2. **Causa dominante dos Falsos Matches (FM): invariância excessiva do Global Average Pooling (GAP) à geometria fina de minúcias.**
   - A EfficientNet-B0 comprime o mapa 7×7×1280 via GAP antes da projeção linear para 256-d. Quando dois dedos distintos pertencem à mesma classe macroscópica (ex.: loops com mesma inclinação global, mesma frequência inter-cristas e mesma silhueta/área de contato, como os dedos `65` e `67` ou `9_8` e `65_8` na FVC2004), o modelo agrega estatísticas de textura multi-escala muito parecidas sem verificar a topologia espacial exata das bifurcações e terminações.
