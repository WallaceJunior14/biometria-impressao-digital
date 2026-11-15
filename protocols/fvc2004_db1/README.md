# Protocolo — fvc2004_db1

Gerado por `python make_protocols.py`. **Não editar à mão.**

- Seed: `42`
- Divisão do set A por identidade (dedo): treino 60 / validação 20 / teste 20; set B → `validation`
- Genuínos: todas as C(8,2)=28 combinações por dedo, sem simétricos.
- Impostores `fvc`: 1ª impressão de cada dedo × 1ª impressão dos demais (protocolo oficial FVC).
- Impostores `exhaustive`: todas as amostras de dedos diferentes.
- `full` = set A completo (avaliação cross-dataset).

## Contagens

| split | dedos | amostras | genuínos | impostores fvc | impostores exhaustive |
|---|---|---|---|---|---|
| train | 60 | 480 | — | — | — |
| validation | 30 | 240 | 840 | 435 | 27.840 |
| test | 20 | 160 | 560 | 190 | 12.160 |
| full | 100 | 800 | 2.800 | 4.950 | — |

## Hashes SHA-256 (conferência com a outra dupla)

Verifique com `python make_protocols.py --verify`.

| arquivo | linhas | sha256 |
|---|---|---|
| `full.csv` | 800 | `23f10a4bcc11186e5b5be87b9065ff3f2dc2294930b1c15a48f6b3b27ff5b5e4` |
| `full_genuine_pairs.csv` | 2800 | `bb4e5ec21558864f112757c5f47962eebfb143d586cffb646ada3722dd5b1559` |
| `full_impostor_pairs_fvc.csv` | 4950 | `cbc3c6e6b77bad30c1c71326c206314d861f69936e18dc9ca949057f2ff1a90f` |
| `full_pairs_fvc.csv` | 7750 | `66ddf6f8e8921f36533e2848e8d4a7b1a52f82bcb961c1b4a2ac1ae162454a83` |
| `test.csv` | 160 | `f430aeec3382b91d2c4ac2cfc9b1935d3d4e3aaa874a853f4f42e8b76db614ca` |
| `test_genuine_pairs.csv` | 560 | `e92fd17dc265046557a023489547b2a7e8bb90535055178270afc019096dbd59` |
| `test_impostor_pairs_exhaustive.csv` | 12160 | `6fd3c72c28942d8ef2db550441f082b22b986ac255062dcd2b940ff79e02082d` |
| `test_impostor_pairs_fvc.csv` | 190 | `dd0518a9114deda01462c8e4b1d494ed24c71500e2b7ebb605696aca91da52f7` |
| `test_pairs_exhaustive.csv` | 12720 | `1f57ac34ebe7d070c4e565e18f39f9a5aa049f8b47ba65ab0a173401eb32ccf2` |
| `test_pairs_fvc.csv` | 750 | `36e9e2296b6abb276cd53bd9c553ee6baa208aef37b6714f7581701097313223` |
| `train.csv` | 480 | `b8da116862bdad3bb3db18eebda8efc4cce7bb9bdcd2feb38a7b4314b68df44e` |
| `validation.csv` | 240 | `3acc209a400b4f057bed261f2df3318e3ab2adcbc35805deffa278fbaccd48c6` |
| `validation_genuine_pairs.csv` | 840 | `b95825fe067a8a4cb8f334d2204b94155bcc7fba91647943c3d48baea2efd5bb` |
| `validation_impostor_pairs_exhaustive.csv` | 27840 | `cdd26565b65587aab6973e86ad948de46e870eab1f52031408b6a37d88cbe668` |
| `validation_impostor_pairs_fvc.csv` | 435 | `6f1c512e78558f6b338975db85909de384ad56b822fc08ba2b9e232606741516` |
| `validation_pairs_exhaustive.csv` | 28680 | `17ba6e67c58fd8a688d9461e64c9c68af9458a076040aeb8aeeb99cfead5476d` |
| `validation_pairs_fvc.csv` | 1275 | `c66a838c731b667c8b2e89c3e0f9e9a2dfb08ce3a590afe6675aa6ce4760e2ec` |
