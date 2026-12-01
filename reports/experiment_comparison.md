# Relatório consolidado dos experimentos

## 1. Objetivo

Comparar o baseline Bigram, o Transformer causal condicionado, diferentes taxas de aprendizado e alterações de arquitetura.

A seleção dos modelos foi realizada com base na loss macro de validação. Os resultados de validação não devem ser interpretados como métricas do conjunto de teste.

## 2. Comparação principal

| Experimento | Loss macro de validação | Melhor época | Parâmetros |
|---|---:|---:|---:|
| larger_transformer | 2.016554 | 12 | 89,940 |
| lr_1e-3_v2 | 2.052469 | 11 | 28,836 |
| Transformer original | 2.087393 | 12 | 28,836 |
| lr_1e-2_v2 | 2.103115 | 10 | 28,836 |
| no_condition_ablation | 2.105496 | 11 | 28,836 |
| lr_1e-4_v2 | 2.135856 | 12 | 28,836 |
| Bigram | 2.426722 | 3 | 6,480 |

![Comparação dos experimentos](figures/all_experiments_validation_comparison.png)

## 3. Baselines e avaliação de teste já registrada

| Modelo | Loss macro de validação | Loss macro de teste |
|---|---:|---:|
| Bigram | 2.426722 | 2.405078 |
| Transformer original | 2.087393 | 2.082083 |

Os valores de teste acima são resultados já registrados nos arquivos originais. Não houve nova avaliação do conjunto de teste nesta consolidação.

## 4. Comparação de learning rates — protocolo v2

O protocolo v2 utilizou a mesma inicialização dos pesos e a mesma ordem de batches de treinamento para as três taxas de aprendizado.

| Learning rate | Loss macro de validação | Melhor época |
|---:|---:|---:|
| 0.001 | 2.052469 | 11 |
| 0.01 | 2.103115 | 10 |
| 0.0001 | 2.135856 | 12 |

Melhor taxa no protocolo v2: **0.001**, com loss macro de validação de **2.052469**.

### Experimentos v1

A primeira comparação de learning rates foi realizada com outro protocolo e seis épocas. Seus resultados são históricos e não devem ser misturados diretamente ao ranking v2.

| Experimento | Learning rate | Loss macro de validação | Melhor época |
|---|---:|---:|---:|
| lr_0.01 | 0.01 | 2.171993 | 6 |
| lr_0.001 | 0.001 | 2.093671 | 6 |
| lr_0.0001 | 0.0001 | 2.203759 | 6 |

## 5. Comparação de arquitetura e condicionamento

| Experimento | Parâmetros | Loss macro de validação | Melhor época |
|---|---:|---:|---:|
| larger_transformer | 89,940 | 2.016554 | 12 |
| no_condition_ablation | 28,836 | 2.105496 | 11 |

### Interpretação

O Transformer maior obteve a menor loss macro de validação entre os experimentos registrados. Entretanto, seu melhor resultado ocorreu na última época configurada (12), portanto a convergência não está demonstrada.

A ablação sem condicionamento apresentou resultado inferior ao Transformer condicionado v2. Isso é compatível com a contribuição do sinal de categoria, mas a comparação não deve ser tratada como prova causal isolada: os hashes de inicialização registrados são diferentes.

## 6. Protocolo e integridade

- Seed dos experimentos v2: 42.
- Otimizador dos experimentos de arquitetura: AdamW.
- Os experimentos v2 não carregaram o conjunto de teste.
- Os experimentos de arquitetura não carregaram o conjunto de teste.
- A seleção dos checkpoints foi baseada na validação.
- Os experimentos foram executados em CPU.

## 7. Limitações

- Os experimentos utilizam uma única seed; não há análise de variabilidade entre seeds.
- O Transformer maior atingiu seu melhor resultado na última época.
- A ablação não possui inicialização idêntica à do experimento condicionado.
- Menor loss não garante, isoladamente, nomes mais naturais ou controle semântico perfeito.
- A avaliação qualitativa identificou limitações no controle das categorias.

## 8. Próxima decisão experimental

O Transformer maior é o principal candidato pelo resultado de validação, mas ainda precisa ser verificado quanto à compatibilidade com a inferência e à estabilidade do treinamento. O checkpoint atualmente utilizado pela API não deve ser considerado automaticamente substituído por este resultado.

A avaliação final no conjunto de teste deve ocorrer somente depois da escolha documentada do checkpoint definitivo.
