# Constituição do Projeto

> Princípios inegociáveis. Toda spec, plano, tarefa e linha de código deve respeitá-los.
> Em caso de conflito, a constituição vence. Origem: enunciado em `docs/Projeto_Final_Disciplina_Biometria.pdf`.

## Contexto

| Item | Valor |
|---|---|
| Equipe | Dupla 4 |
| Modalidade | Impressão digital |
| Tarefa | Verificação biométrica 1:1 (genuíno × impostor) |
| Base principal | FVC2004 DB1 |
| Segunda base | FVC2002 DB1 |
| CNN | EfficientNet-B0 (família EfficientNet), pré-treinada ImageNet-1k via `timm` |
| Dupla parceira | Dupla 3 (base principal FVC2002 DB1) — família de CNN **diferente** |

## Princípios

| ID | Princípio | Seção do enunciado |
|---|---|---|
| CONST-01 | **Embedding, não classificação.** A saída do sistema é um vetor L2-normalizado; a decisão vem de *matching* entre dois embeddings. A cabeça de classificação (ArcFace) existe só no treino e é descartada na inferência. | 5, 29.4 |
| CONST-02 | **Separação por identidade.** Treino, validação e teste são disjuntos por dedo. Nunca dividir por imagem. Verificado por teste automatizado. | 9, 29.6 |
| CONST-03 | **Teste é intocável.** Threshold e hiperparâmetros são escolhidos apenas na validação; o threshold é salvo em arquivo e congelado antes de qualquer leitura do teste. | 13, 29.7 |
| CONST-04 | **Reprodutibilidade total.** Tudo parametrizado em `config.yaml`; seeds fixas (protocolo = 42; treino = 42, 123, 2026); cada resultado do artigo é gerado por um comando documentado no README. | 12, 17, 20, 29.16 |
| CONST-05 | **Protocolo compartilhado.** Os CSVs de `protocols/` são determinísticos e versionados; os mesmos pares são usados por qualquer CNN avaliada na mesma base (inclusive a da Dupla 3). | 11, 12, 29.8 |
| CONST-06 | **Matching padrão = cosseno.** Outras métricas só como adicionais; resultados com cosseno sempre preservados. | 8 |
| CONST-07 | **Cross-dataset sem fine-tuning.** O modelo é congelado na base de origem e só avaliado na base de destino. | 16.3, 29.11 |
| CONST-08 | **Todos os scores são salvos.** `scores.csv` (`amostra_1,amostra_2,tipo,score`) e `metrics.json` para todo experimento. | 11, 25 |
| CONST-09 | **Datasets não vão para o repositório.** README explica obtenção e organização em `datasets/`. | 22, 29.15 |
| CONST-10 | **Transparência do modelo.** Declarar arquitetura, origem dos pesos, dataset de pré-treino, camadas congeladas/treinadas, loss, dimensão do embedding, nº de parâmetros, tamanho do arquivo, tempo de inferência e hardware. | 4, 18, 23 |
| CONST-11 | **Pré-processamento alinhado com a Dupla 3.** Pipeline mínimo: ROI → cinza → normalização → redimensionamento. Qualquer diferença é documentada e justificada. | 7 |
| CONST-12 | **Resultado negativo é válido.** Não ajustar protocolo para "melhorar" números; reportar e analisar. | 1, 29.18 |

## Convenções

- **Identidade** = um dedo (`<db>/<set>/<finger_id>`). IDs 1–100 = set A, 101–110 = set B.
- **Amostra** = um arquivo `<finger_id>_<impression>.tif` (impressão 1–8).
- **Score** = similaridade de cosseno ∈ [-1, 1]; maior = mais semelhante.
- **Decisão**: `score >= threshold` → genuíno (match).
- **Experimentos** gravam em `results/<exp_id>/` (ex.: `results/A_fvc2004_seed42/`).
- **Rastreabilidade**: requisitos são `REQ-<MÓDULO>-NN`; tarefas em `specs/tasks.md` citam os REQs que cumprem; testes em `tests/` citam o REQ verificado.

## Fluxo SDD

```
constitution → spec (o quê + critérios de aceite) → plan (como) → tasks → implement → verify (tests) → results
```

Nenhuma implementação começa sem a spec do módulo aprovada. Mudança de requisito → atualizar a spec primeiro.
