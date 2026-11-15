# Spec 06 — Cross-dataset (Experimentos B e C)

**Status:** rascunho · **Constituição:** CONST-05, 07 · **Enunciado:** §16.2, §16.3

## Objetivo
Medir a generalização do modelo congelado quando o sensor/domínio muda, e preencher a nossa linha da matriz 2 CNNs × 2 datasets.

```
FVC2004 DB1 → fine-tuning → modelo CONGELADO → FVC2002 DB1 → avaliação (sem nenhum ajuste)
```

## Requisitos

| ID | Requisito |
|---|---|
| REQ-CROSS-01 | Avaliar o checkpoint da FVC2004 nos pares do **set A completo** da FVC2002 (protocolo oficial FVC: 2 800 genuínos / 4 950 impostores). |
| REQ-CROSS-02 | Nenhum parâmetro do modelo, do pré-processamento ou do threshold é recalculado com dados da FVC2002. |
| REQ-CROSS-03 | Reportar dois cenários de decisão: τ da origem (principal) e EER da destino (só referência, sem decisão). |
| REQ-CROSS-04 | Avaliar também nos pares de **teste** da FVC2002 (20 dedos), que são os mesmos que a Dupla 3 usa in-domain, para comparação direta na matriz. |
| REQ-CROSS-05 | (Opcional, se der tempo) treinar a mesma EfficientNet-B0 na FVC2002 e avaliar na FVC2004, fechando a matriz cruzada da nossa CNN. |
| REQ-CROSS-06 | Tabela `results/summary/cross_matrix.md`: linhas = CNN (nossa / Dupla 3), colunas = FVC2004 / FVC2002, células = EER e AUC (média ± desvio). |

## Saídas
`results/C_fvc2004_to_fvc2002_seed{s}/` com `scores.csv`, `metrics.json`, figuras.

## Critérios de aceite
- [ ] Log prova que nenhum gradiente foi calculado (modelo em `eval()`, `torch.no_grad()`).
- [ ] Queda de desempenho (Δ EER) reportada e discutida com hipóteses (sensor, resolução, área de captura, distorção).
