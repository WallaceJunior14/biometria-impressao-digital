# Obtenção e organização dos datasets

Este guia explica, passo a passo, como obter **legalmente** as bases FVC2004 DB1 e FVC2002 DB1 e como organizá-las em `datasets/`. Os dados originais **não** são redistribuídos neste repositório (§22 do enunciado; a pasta `datasets/` está no `.gitignore`).

---

## 1. Fonte oficial

| Item | Valor |
|---|---|
| Página oficial | <http://bias.csr.unibo.it/fvc2004/download.asp> (BioLab, Universidade de Bolonha) |
| Origem dos dados | Material suplementar (ESM) do capítulo 4 do livro *Handbook of Fingerprint Recognition*, 3ª ed., D. Maltoni, D. Maio, A. K. Jain, J. Feng, Springer, 2022 ([DOI 10.1007/978-3-030-83624-5](https://link.springer.com/book/10.1007/978-3-030-83624-5)) |
| Link direto (indicado na página oficial) | <https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-030-83624-5_4/MediaObjects/74034_3_En_4_MOESM1_ESM.zip> |
| Arquivo | `74034_3_En_4_MOESM1_ESM.zip` |
| Tamanho | 869 928 818 bytes (~870 MB) |
| MD5 (informado pelo servidor) | `0412227e3a8c99ab9b0022b8aef9912d` |
| Acesso | Gratuito, sem login (verificado em 14/11/2026) |
| Conteúdo | FVC2000, FVC2002 e FVC2004 **completas** (sets A e B de DB1–DB4) + demo do SFinGe |

> ⚠️ Não use cópias de terceiros (Kaggle, GitHub etc.). Algumas circulam já segmentadas/binarizadas em JPG, o que pula etapas do pipeline obrigatório (§6–7) e não tem origem garantida.

---

## 2. Atalho automático

Os passos 1 a 5 abaixo também podem ser feitos por um único comando, que é o usado no Colab:

```bash
python setup_datasets.py                       # baixa, confere o MD5 e instala só o DB1
python setup_datasets.py --zip CAMINHO/74034_3_En_4_MOESM1_ESM.zip   # usa um zip já baixado
```

Ele grava só os arquivos necessários, com nomes validados (nunca o caminho que vem dentro do zip). O resultado é idêntico, arquivo por arquivo, ao da instalação manual.

## 3. Passo a passo manual

### Passo 1: Baixar
Acesse a página oficial (seção 1) e clique em **"link"**, na frase *"The files are attached to the chapter 4 and they can be downloaded from the following link"*. Isso baixa o `74034_3_En_4_MOESM1_ESM.zip` (~870 MB).

### Passo 2: Conferir a integridade (opcional)
```bash
certutil -hashfile 74034_3_En_4_MOESM1_ESM.zip MD5      # Windows
md5sum 74034_3_En_4_MOESM1_ESM.zip                      # Linux/Mac
```
O resultado deve ser `0412227e3a8c99ab9b0022b8aef9912d`.

### Passo 3: Extrair
Extraia o zip em qualquer pasta **fora** do projeto (ex.: `Downloads/`). A estrutura resultante é:

```
74034_3_En_4_MOESM1_ESM/
└── 74034_3_En_4_MOESM1_ESM/
    ├── README.txt                 ← descrição oficial do pacote
    ├── FVC2000/  (409 MB)         ✗ não usado
    ├── FVC2002/  (442 MB)
    │   ├── Dbs/
    │   │   ├── Db1_a/  (800 .tif) ✓ USADO
    │   │   ├── Db1_b/  (80 .tif)  ✓ USADO
    │   │   ├── Db2_a … Db4_b      ✗ outros sensores, não usados
    │   │   ├── index_a.MFR / .MFA ✓ USADO (pares oficiais do set A)
    │   │   └── index_B.MFR / .MFA ✓ USADO (pares oficiais do set B)
    │   └── Doc/FVC2002_results_summary.pdf   ✓ copiado (referência)
    ├── FVC2004/  (586 MB)
    │   ├── Dbs/
    │   │   ├── DB1_A/  (800 .tif) ✓ USADO
    │   │   ├── DB1_B/  (80 .tif)  ✓ USADO
    │   │   ├── DB2_A … DB4_B      ✗ outros sensores, não usados
    │   │   └── index_a/B.MFR/.MFA ✓ USADO
    │   └── Doc/ (atalhos .url para os artigos)
    └── SFINGE/                    ✗ gerador sintético, não usado
```

### Passo 4: Copiar só o necessário para `datasets/`
Das ~1,4 GB extraídas, usamos **~390 MB**:

| Origem (dentro de `74034_3_En_4_MOESM1_ESM/74034_3_En_4_MOESM1_ESM/`) | Destino no projeto |
|---|---|
| `FVC2004/Dbs/DB1_A/*.tif` + `FVC2004/Dbs/DB1_B/*.tif` | `datasets/FVC2004_DB1/` |
| `FVC2004/Dbs/index_*.MF?` | `datasets/FVC2004_DB1/official_index/` |
| `FVC2002/Dbs/Db1_a/*.tif` + `FVC2002/Dbs/Db1_b/*.tif` | `datasets/FVC2002_DB1/` |
| `FVC2002/Dbs/index_*.MF?` | `datasets/FVC2002_DB1/official_index/` |
| `README.txt`, `FVC2000/Doc/fvc2000_report.pdf`, `FVC2002/Doc/FVC2002_results_summary.pdf` | `datasets/docs_fvc/` |

Comandos (Git Bash; ajuste `SRC` para onde você extraiu):

```bash
SRC="$HOME/Downloads/74034_3_En_4_MOESM1_ESM/74034_3_En_4_MOESM1_ESM"
DST="datasets"
mkdir -p $DST/FVC2004_DB1/official_index $DST/FVC2002_DB1/official_index $DST/docs_fvc
cp "$SRC"/FVC2004/Dbs/DB1_A/*.tif "$SRC"/FVC2004/Dbs/DB1_B/*.tif $DST/FVC2004_DB1/
cp "$SRC"/FVC2002/Dbs/Db1_a/*.tif "$SRC"/FVC2002/Dbs/Db1_b/*.tif $DST/FVC2002_DB1/
cp "$SRC"/FVC2004/Dbs/index_*.MF? $DST/FVC2004_DB1/official_index/
cp "$SRC"/FVC2002/Dbs/index_*.MF? $DST/FVC2002_DB1/official_index/
cp "$SRC"/README.txt $DST/docs_fvc/README_ESM.txt
cp "$SRC"/FVC2000/Doc/fvc2000_report.pdf "$SRC"/FVC2002/Doc/FVC2002_results_summary.pdf $DST/docs_fvc/
```

> Os sets A e B ficam juntos na mesma pasta: não há colisão de nomes (A = dedos 1–100, B = dedos 101–110), e o código identifica o set pelo número do dedo.

### Passo 5: Conferir a estrutura final

```
datasets/
├── FVC2004_DB1/                 880 .tif (640×480, 500 dpi) — ~262 MB
│   ├── 1_1.tif … 100_8.tif      set A
│   ├── 101_1.tif … 110_8.tif    set B
│   └── official_index/          index_a.MFR (2800 genuínos), index_a.MFA (4950 impostores), index_B.*
├── FVC2002_DB1/                 880 .tif (388×374, 500 dpi) — ~125 MB
│   ├── 1_1.tif … 110_8.tif
│   └── official_index/
└── docs_fvc/                    README_ESM.txt, fvc2000_report.pdf, FVC2002_results_summary.pdf
```

### Passo 6: Gerar os protocolos e validar
```bash
python make_protocols.py            # gera protocols/fvc2004_db1/ e protocols/fvc2002_db1/
python make_protocols.py --verify   # confere os hashes SHA-256
python -m pytest                    # inclui a comparação com as listas oficiais da FVC
```

Resultado esperado: **13 testes passando**. O teste `tests/test_official_index.py` confirma que os pares `full` gerados são **idênticos** aos oficiais (`index_a.MFR` / `index_a.MFA`) nas duas bases.

### Passo 7 (opcional): Liberar espaço
Depois de copiar, a pasta extraída e o zip podem ser apagados de `Downloads/`. Sempre é possível baixar de novo pelo link oficial.

---

## 4. O que ficou de fora e por quê

| Conteúdo | Tamanho aprox. | Motivo |
|---|---|---|
| FVC2000 (todas as DBs) | 409 MB | Fora do escopo da Dupla 4 (só o relatório PDF foi mantido, pois documenta a estrutura das bases) |
| FVC2002 DB2–DB4 | ~330 MB | Outros sensores, fora do escopo |
| FVC2004 DB2–DB4 | ~320 MB | Outros sensores, fora do escopo |
| SFINGE | 9 MB | Gerador sintético (instalador `.exe`/`.msi`), não usado |
| Códigos-fonte C (`Src/`) | — | Exemplos para os competidores originais da FVC, não usados |

---

## 5. Registro da instalação (Dupla 4)

| Data | Ação |
|---|---|
| 14/11/2026 | Download do ESM oficial (870 MB) e extração em `Downloads/` |
| 14/11/2026 | Os sets B baixados antes pelo site da FVC são idênticos (byte a byte) aos do ESM |
| 14/11/2026 | DB1 A+B de 2004 e 2002 + `official_index` + docs copiados para `datasets/` (~387 MB) |
| 14/11/2026 | `make_protocols.py` executado; os pares `full` conferem com as listas oficiais da FVC |
