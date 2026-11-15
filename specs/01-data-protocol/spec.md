# Spec 01 — Dados e Protocolo

**Status:** rascunho · **Constituição:** CONST-02, 04, 05, 09 · **Enunciado:** §9, §11, §12

## Objetivo
Carregar FVC2004 DB1 e FVC2002 DB1 a partir de `datasets/`, dividir identidades em treino/validação/teste com seed fixa e gerar pares genuínos e impostores determinísticos, compartilháveis com a Dupla 3.

## Fatos sobre as bases

| | FVC2004 DB1 | FVC2002 DB1 |
|---|---|---|
| Sensor | óptico, CrossMatch V300 | óptico, Identix TouchView II |
| Imagem | 640 × 480, 500 dpi, `.tif` | 388 × 374, 500 dpi, `.tif` |
| Set A | dedos 1–100 × 8 impressões | dedos 1–100 × 8 impressões |
| Set B | dedos 101–110 × 8 impressões | dedos 101–110 × 8 impressões |
| Observação | distorção/rotação proposital na coleta | coleta mais controlada |

Organização local (busca recursiva por `<dedo>_<impressão>.tif`; subpastas `DB1_A/`/`DB1_B/` são opcionais):
```
datasets/
├── FVC2004_DB1/1_1.tif ... 100_8.tif   (set A)
│               101_1.tif ... 110_8.tif (set B)
└── FVC2002_DB1/...
```
O set (A/B) é inferido pelo ID do dedo (≤100 → A).

## Requisitos

| ID | Requisito |
|---|---|
| REQ-DATA-01 | Indexar todas as amostras de uma base num DataFrame com colunas `dataset, set, finger_id, impression, path`. |
| REQ-DATA-02 | Falhar com mensagem clara se a pasta não existir ou se algum dedo não tiver exatamente 8 impressões. |
| REQ-PROT-01 | Para **cada** base, dividir os 100 dedos do set A em 60/20/20 (treino/validação/teste) por identidade, com `seed=42`. Os 10 dedos do set B vão para a validação. |
| REQ-PROT-02 | Gerar para cada base `train.csv`, `validation.csv`, `test.csv` (colunas: `sample, finger_id, impression, path_rel`). |
| REQ-PROT-03 | Pares **genuínos**: todas as C(8,2)=28 combinações de impressões do mesmo dedo, sem pares simétricos. |
| REQ-PROT-04 | Pares **impostores** em dois modos: `fvc` (1ª impressão de cada dedo × 1ª impressão dos demais, sem simétricos — protocolo oficial FVC) e `exhaustive` (todas as amostras de dedos diferentes). |
| REQ-PROT-05 | Gerar conjuntos de pares para: (a) validação, (b) teste in-domain (dedos de teste), (c) base inteira — set A completo — para cross-dataset. Arquivos: `{split}_genuine_pairs.csv`, `{split}_impostor_pairs.csv`, `{split}_pairs.csv` (união com coluna `tipo`). |
| REQ-PROT-06 | Geração idempotente: rodar duas vezes produz arquivos byte a byte idênticos. |
| REQ-PROT-07 | Gravar `protocols/<db>/README.md` com contagens (identidades, amostras, genuínos, impostores) e o hash SHA-256 de cada CSV, para conferência com a Dupla 3. |

## Contagens esperadas (critério de aceite)

| Conjunto | Dedos | Amostras | Genuínos | Impostores `fvc` | Impostores `exhaustive` |
|---|---|---|---|---|---|
| treino | 60 | 480 | — | — | — |
| validação | 30 | 240 | 840 | 435 | 27 840 |
| teste | 20 | 160 | 560 | 190 | 12 160 |
| set A completo (`full`) | 100 | 800 | 2 800 | 4 950 | não gerado* |

\* O cross-dataset usa o protocolo oficial (`fvc`). Os modos gerados por split ficam em `protocol.pair_sets` no `config.yaml`.

**Arquivos por base** (`protocols/<db>/`): `{train,validation,test,full}.csv`, `{split}_genuine_pairs.csv`, `{split}_impostor_pairs_{modo}.csv`, `{split}_pairs_{modo}.csv` (união, colunas `amostra_1,amostra_2,tipo`), `manifest.json` (hashes) e `README.md`.

## Critérios de aceite
Verificados com dataset sintético em `tests/test_protocol.py` (11 testes):
- [x] Interseção de `finger_id` entre treino, validação e teste = ∅.
- [x] Contagens idênticas à tabela acima.
- [x] Duas execuções → mesmos SHA-256; `--verify` detecta arquivo adulterado.
- [x] Nenhum par genuíno mistura dedos; nenhum par impostor tem o mesmo dedo; sem simétricos.
- [x] Executado nos dados reais (14/11/2026): os pares `full` (2 800 genuínos / 4 950 impostores) são idênticos às listas oficiais `index_a.MFR`/`index_a.MFA` da FVC nas duas bases (`tests/test_official_index.py`).

## Decisões
- **D-01:** O protocolo oficial FVC é definido sobre a base inteira, o que conflita com treinar na mesma base. Solução: na base principal, o teste usa a regra FVC restrita aos 20 dedos de teste; como 190 impostores tornam TAR@FAR=1% instável, o modo `exhaustive` é o principal in-domain e o `fvc` é reportado em paralelo. No cross-dataset (base nunca vista), usa-se o protocolo oficial completo (2 800 / 4 950).
- **D-02 (compartilhamento com a Dupla 3):** os CSVs das **duas** bases são gerados pelo mesmo script e seed. A Dupla 3 usa o split da FVC2002 para treinar e nós usamos o da FVC2004; os pares de teste e de base completa ficam idênticos para ambas as CNNs.
