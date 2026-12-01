# Decisão do checkpoint oficial da entrega

- **Data da decisão:** 2026-11-30, 23:44 (horário de Brasília, UTC-3).
- **Registrado antes de qualquer avaliação deste checkpoint no conjunto de teste.**

## 1. Checkpoint aprovado

| Item | Valor |
|---|---|
| Caminho | `models/experiments_v2/transformer_lr_1e-3_v2.pt` |
| SHA-256 | `b08406b01f6bf3c5dbbae6d28c4e770db092a08111cc9f987212c12a3c80a853` |
| Experimento | `lr_1e-3_v2` (protocolo `v2_matched_initialization_and_batch_order`) |
| Arquitetura | Transformer causal por caractere, condicionado por token de categoria |
| d_model / n_heads / n_layers | 32 / 4 / 2 |
| context_length / dropout | 32 / 0,1 |
| Vocabulário | 36 tokens |
| Parâmetros | 28.836 |
| Otimizador | AdamW, learning rate 0,001, weight decay 0,01, gradient clipping |
| Seed / ordem dos dados | 42 / 42 |
| Hash dos pesos iniciais | `21fffd874e7c2c0d3494d16598573159c38b9c96d5ff41e8ee99198bd1457717` |
| Melhor época | 11 (de 12 configuradas; parada antecipada não disparou) |
| Macro loss de validação | 2,052469 |

Fonte das métricas de validação: `reports/metrics/experiments_v2/transformer_lr_1e-3_v2.json` e o próprio checkpoint.

## 2. Critério e justificativa

O critério principal do projeto é a macro loss de validação. Ela não foi aplicada isoladamente: a escolha pondera também a qualidade da evidência experimental, a complexidade e a reprodutibilidade.

O v2 1e-3 foi escolhido porque:

1. Vem do experimento de learning rate com protocolo controlado. As três taxas partiram dos mesmos pesos iniciais (hash `21fffd87…`) e usaram a mesma ordem de batches.
2. A melhor época (11) é anterior à última configurada (12). Há um indício de platô, embora não uma prova de convergência.
3. Tem cerca de 3,1 vezes menos parâmetros que o Transformer maior (28.836 contra 89.940).
4. A avaliação automatizada heurística não demonstrou vantagem do modelo maior: média geral 4,77 contra 4,79, diferença −0,03, IC95% aproximado [−0,13; 0,08].
5. Oferece o melhor equilíbrio entre evidência experimental, simplicidade e reprodutibilidade. As 3 execuções do protocolo v2 estão no MLflow, e o checkpoint traz metadados completos.

**Esta decisão não afirma que o v2 tem a menor macro loss de validação absoluta.** O Transformer maior teve menor loss de validação (2,016554).

## 3. Alternativa considerada

| Item | Valor |
|---|---|
| Caminho | `models/experiments_comparison/larger_transformer.pt` |
| Arquitetura | d_model 48, 4 heads, 3 camadas, contexto 32 |
| Parâmetros | 89.940 |
| Macro loss de validação | 2,016554, na época 12 (a última configurada) |

Não foi escolhida porque:

- o melhor resultado ocorreu na última época, com a validação ainda caindo, e não há evidência de convergência;
- houve uma única seed, então não se sabe se a vantagem (cerca de 0,036, ou 1,7%) supera a variação entre execuções;
- o ganho não apareceu na avaliação automatizada;
- o modelo não está registrado no MLflow.

Esse modelo **não será avaliado no conjunto de teste**.

## 4. Limitações da decisão

- Todos os experimentos usaram uma única seed. Não há estimativa de variância.
- Nenhum modelo tem convergência comprovada em 12 épocas.
- A comparação de arquitetura não tem inicialização pareada. Arquiteturas de tamanhos diferentes não admitem pesos iniciais idênticos.
- A avaliação automatizada usa regras heurísticas, tem efeito teto e não substitui a avaliação humana.
- A avaliação humana cega ainda está pendente.
- A categoria bíblico|feminino tem apenas 15 nomes na validação. A métrica dessa categoria é ruidosa.
- As execuções no MLflow foram importadas depois do treino, não registradas durante o treino.
- O controle condicional observado na análise qualitativa é fraco.

## 5. Declaração

A escolha deste checkpoint foi feita **antes** de qualquer avaliação dele no conjunto de teste. Este documento não contém nenhum resultado de teste. O conjunto de teste será usado uma única vez, apenas para este checkpoint, e o resultado será registrado separadamente em `reports/metrics/final_evaluation/`.

Os únicos resultados de teste que já existiam no projeto antes desta decisão são do baseline bigrama e do Transformer original (`models/transformer_best.pt`). Eles foram gerados automaticamente ao fim dos respectivos treinos e não foram usados nesta escolha.
