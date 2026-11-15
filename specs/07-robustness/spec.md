# Spec 07 — Robustez (Experimento D)

**Status:** rascunho · **Constituição:** CONST-03, 04 · **Enunciado:** §16.4

## Objetivo
Medir como o desempenho degrada com blur e rotação em 4 níveis.

## Requisitos

| ID | Requisito |
|---|---|
| REQ-ROB-01 | Perturbações aplicadas à imagem **bruta**, antes do pré-processamento (simulam aquisição ruim). |
| REQ-ROB-02 | Blur gaussiano σ ∈ {0; 1,0; 2,0; 3,5} e rotação ∈ {0°; 10°; 25°; 45°} (níveis original/baixo/médio/alto, definidos no `config.yaml`). |
| REQ-ROB-03 | Perturbar **só a segunda amostra** de cada par (cenário galeria limpa × probe degradado); documentado no artigo. |
| REQ-ROB-04 | Usar os pares de teste in-domain e o threshold congelado da validação. |
| REQ-ROB-05 | A rotação usa ângulo com sinal sorteado por amostra (seed 42), determinístico. |
| REQ-ROB-06 | Saída: `results/D_robustness/<perturbação>_<nível>/metrics.json` + gráfico `robustness_curves.png` (EER e FNMR × nível) + figura com exemplos visuais dos níveis. |

## Critérios de aceite
- [ ] O nível "original" reproduz exatamente as métricas do Experimento A.
- [ ] 2 perturbações × 4 níveis × 3 seeds avaliados.
