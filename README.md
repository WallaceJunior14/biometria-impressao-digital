# Verificação 1:1 de Impressão Digital com CNN: EfficientNet-B0 + ArcFace

Projeto final da disciplina de Biometria, UTFPR Ponta Grossa, **Dupla 4**.

> 🚧 Em desenvolvimento (Spec-Driven Development). As seções marcadas com *TBD* serão preenchidas com os valores reais ao final dos experimentos.

## Resumo

| Item | Valor |
|---|---|
| Modalidade | Impressão digital, verificação 1:1 |
| Base principal | FVC2004 DB1 (desenvolvimento / fine-tuning) |
| Segunda base | FVC2002 DB1 (cross-dataset, sem fine-tuning) |
| CNN | EfficientNet-B0 (`timm`) |
| Pré-treinamento | ImageNet-1k (pesos `timm`) |
| Camadas congeladas | stem + 3 primeiros blocos até a época 5; depois, tudo treinável |
| Função de perda | ArcFace (s=30, m=0,5) |
| Embedding | 256-d, L2-normalizado |
| Matching | similaridade de cosseno |
| Threshold | ponto de EER na **validação**, congelado antes do teste |
| Seeds | protocolo: 42 · treino: 42, 123, 2026 |
| Nº de parâmetros / tamanho | 4,34 M (inferência, sem ArcFace) / 16,8 MB (`best.pt`) |
| Hardware | NVIDIA GeForce GTX 1650 (4 GB), PyTorch 2.6 + CUDA 12.4, AMP; ~6 min por seed |

## Pré-processamento

`escala de cinza → ROI (variância de blocos 16×16) → controle de qualidade/FTA → janela fixa de 400 px centrada na ROI (preserva a escala física @ 500 dpi) → normalização média/variância (z-score da ROI, ±2σ) → resize 224×224 → 3 canais + normalização ImageNet`

```bash
python preprocess.py                          # gera cache/processed/full/, results/quality/full/, paper/figures/pipeline_*.png
python preprocess.py --variant no_normalization   # variantes de ablação
```

Detalhes, decisões e resultados (FTA = 0% nas duas bases): [`specs/02-preprocessing/spec.md`](specs/02-preprocessing/spec.md) e `config.yaml`.

## Obtenção dos datasets

Os datasets **não** são redistribuídos neste repositório. As bases completas (sets A e B) são distribuídas gratuitamente como material suplementar do *Handbook of Fingerprint Recognition* (3ª ed., Springer 2022), com link na [página oficial da FVC2004](http://bias.csr.unibo.it/fvc2004/download.asp).

**Passo a passo completo (download, pastas usadas, cópia e validação): [docs/DATASETS.md](docs/DATASETS.md).**

Estrutura final:

```
datasets/
├── FVC2004_DB1/1_1.tif … 100_8.tif  (set A)  +  101_1.tif … 110_8.tif  (set B)
└── FVC2002_DB1/1_1.tif … 100_8.tif  (set A)  +  101_1.tif … 110_8.tif  (set B)
```

As subpastas `DB1_A/` e `DB1_B/` também são aceitas, porque a busca é recursiva.

## Protocolos e testes

```bash
python make_protocols.py            # gera protocols/<db>/ (splits, pares, manifest.json, README.md)
python make_protocols.py --verify   # confere hashes (ex.: CSVs compartilhados com a outra dupla)
python -m pytest                    # critérios de aceite das specs
```

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Treino

**Google Colab (GPU), recomendado:** abra [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) no Colab e execute as células. O notebook clona este repositório, baixa as bases da fonte oficial, gera o pré-processamento, roda os testes, treina as 3 seeds e salva tudo no Google Drive.

**Local / outra máquina com GPU:**

```bash
python setup_datasets.py            # baixa o ESM oficial (~870 MB), confere o MD5 e instala só o DB1 em datasets/
python make_protocols.py --verify
python preprocess.py
python train.py --seed 42           # repetir com --seed 123 e --seed 2026
```

Saídas: `checkpoints/<run>/best.pt` (não versionado) e `results/train/<run>/` (`history.csv`, `training_curves.png`, `model_card.json`).

## Reproduzir os resultados

*TBD:* comandos finais em `run_all.sh`. Comandos previstos em [`specs/plan.md`](specs/plan.md#comandos-alvo-readme).

## Protocolo

- Divisão por **identidade** (dedo): 60 treino / 20 validação (+10 do set B) / 20 teste, seed 42.
- Genuínos: todas as 28 combinações de impressões por dedo. Impostores: modo `exhaustive` (in-domain) e protocolo oficial FVC (cross-dataset).
- CSVs versionados em `protocols/`, com hashes SHA-256 para conferência entre as duplas.

## Estrutura

```
specs/        constituição, specs por módulo, plano técnico e tarefas (SDD)
src/          biblioteca (fingerprint/)
*.py          scripts do pipeline (make_protocols, preprocess, train, extract_embeddings, evaluate, robustness, ablation, error_analysis)
protocols/    divisões e pares (versionados)
results/      scores.csv, metrics.json e figuras de cada experimento (versionados)
paper/        artigo e figuras
datasets/     dados originais (NÃO versionados)
```

## Resultados

Tabela padronizada completa (§26 do enunciado): [`results/summary/standard_table.md`](results/summary/standard_table.md) (e versão LaTeX em [`results/summary/standard_table.tex`](results/summary/standard_table.tex)).

**Experimento A — FVC2004 DB1 (`test`, 3 seeds: 42, 123, 2026):**

| Modo de impostores | Pares (gen / imp) | Threshold τ (val) | EER | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | Tempo GPU / CPU |
|---|---|---|---|---|---|---|---|---|
| `exhaustive` (principal) | 560 / 12.160 | 0,2105 ± 0,0054 | **15,02% ± 0,64%** | **0,9262 ± 0,0048** | 15,69% ± 0,64% | 14,23% ± 0,81% | 36,79% ± 1,46% | 7,19 ± 0,43 ms / 20,56 ± 0,54 ms |
| `fvc` (oficial FVC) | 560 / 190 | 0,2105 ± 0,0054 | 15,63% ± 1,05% | 0,9185 ± 0,0026 | 17,37% ± 1,90% | 14,23% ± 0,81% | 35,89% ± 13,70%* | 7,19 ± 0,43 ms / 20,56 ± 0,54 ms |

*\*No modo oficial FVC há apenas 190 pares impostores no split de teste (1,9 falsas aceitações esperadas em FAR=1%).*

**Experimento C — Cross-dataset FVC2004 DB1 → FVC2002 DB1 (sem fine-tuning, $\tau$ congelado na FVC2004, 3 seeds):**

| Conjunto na FVC2002 DB1 | Modo de impostores | Pares (gen / imp) | Threshold τ (FVC2004 val) | EER destino | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | ΔEER vs. FVC2004 |
|---|---|---|---|---|---|---|---|---|---|
| `full` (set A, 100 dedos) | `fvc` (oficial FVC) | 2.800 / 4.950 | 0,2105 ± 0,0054 | **16,68% ± 0,76%** | **0,9126 ± 0,0044** | 20,54% ± 0,70% | 13,67% ± 1,50% | 37,12% ± 2,34% | +1,66 p.p. (+1,05 p.p. vs `fvc`) |
| `test` (20 dedos, Dupla 3) | `exhaustive` | 560 / 12.160 | 0,2105 ± 0,0054 | **15,94% ± 0,60%** | **0,9148 ± 0,0063** | 20,13% ± 0,61% | 12,32% ± 1,25% | 36,19% ± 3,15% | +0,92 p.p. |
| `test` (20 dedos, Dupla 3) | `fvc` (oficial FVC) | 560 / 190 | 0,2105 ± 0,0054 | 18,22% ± 1,47% | 0,8992 ± 0,0074 | 23,16% ± 1,90% | 12,32% ± 1,25% | 33,27% ± 3,22%* | +2,59 p.p. vs `fvc` |

Matriz 2×2 e análise técnica completa ($\Delta$EER e deslocamento de threshold): [`results/summary/cross_matrix.md`](results/summary/cross_matrix.md).

**Experimento D — Robustez a Blur e Rotação (FVC2004 DB1 / `test`, galeria limpa × probe degradado na imagem bruta, 3 seeds):**

| Perturbação | Original | Baixa (`σ=1 px` / `±10°`) | Média (`σ=2 px` / `±25°`) | Alta (`σ=3,5 px` / `±45°`) |
|---|---|---|---|---|
| **Blur gaussiano** (EER / FNMR@τ) | 15,02% ± 0,64% / 14,23% | 14,83% ± 1,24% / 15,60% | 22,39% ± 1,61% / 33,33% | 47,77% ± 0,65% / 95,63% *(85% FTA-QC)* |
| **Rotação** (EER / FNMR@τ) | 15,02% ± 0,64% / 14,23% | 15,46% ± 0,65% / 15,65% | 17,22% ± 0,47% / 21,13% | 24,37% ± 1,15% / 46,43% |

Curvas, exemplos visuais e discussão: [`results/summary/robustness.md`](results/summary/robustness.md) e `results/D_robustness/`.

**Estudo de Ablação — Normalização de Intensidade (`no_normalization` vs. `full`, seed 42 retreinada do zero):**

| Variante (seed 42) | In-domain FVC2004 / `test` (`exhaustive`) | Cross-dataset FVC2002 / `full` (`fvc`) | Cross-dataset FVC2002 / `test` (`exhaustive`) | Salto In-domain → Cross (`test`) |
|---|---|---|---|---|
| **`full`** (com z-score ±2σ na ROI) | EER **15,71%** · AUC 0,9216 | EER **16,43%** · AUC 0,9137 | EER **15,89%** · AUC 0,9114 | **+0,18 p.p.** |
| **`no_normalization`** (sem normalização) | EER **12,32%** (-3,39 p.p.) · AUC 0,9470 | EER **15,76%** (-0,67 p.p.) · AUC 0,9186 | EER **17,23%** (+1,34 p.p.) · AUC 0,9099 | **+4,91 p.p.** |

Tabelas completas e interpretação física/biométrica: [`results/summary/ablation.md`](results/summary/ablation.md).

## Versão avaliada

*TBD:* tag `final-v1.0`.
