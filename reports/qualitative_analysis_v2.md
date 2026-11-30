# Avaliacao qualitativa do gerador - Versao 2

## Configuracao

- Checkpoint: `models/experiments_v2/transformer_lr_1e-3_v2.pt`
- Epoca selecionada: 11
- Validation macro loss: 2.052469
- Amostras geradas: 25
- Cinco condicoes, cinco nomes por condicao.
- Conjunto de teste nao foi carregado.

## Indicadores

| Indicador | Resultado |
|---|---:|
| Correspondencias exatas com o treino | 10/25 (40.0%) |
| Correspondencias na mesma categoria | 2/25 (8.0%) |
| Correspondencias em outra categoria | 8 |
| Repeticoes entre as 25 geracoes | 0 |
| Aparencia artificial na revisao | 4 |

Correspondencia exata com o treino nao significa, isoladamente, vazamento entre treino e teste. Neste caso, e um sinal de reproducao de exemplos vistos durante o treinamento.

## Resultados por condicao

| Condicao | Gerados | Match no treino | Match na mesma categoria |
|---|---:|---:|---:|
| biblico / feminino | 5 | 0 | 0 |
| biblico / masculino | 5 | 1 | 0 |
| brasileiro / intermediario | 5 | 3 | 0 |
| brasileiro / menos_comum | 5 | 4 | 0 |
| brasileiro / popular | 5 | 2 | 2 |

## Revisao dos 25 nomes

| Condicao solicitada | Nome | Encontrado no treino | Categoria no treino | Avaliacao |
|---|---|---|---|---|
| biblico / masculino | ahiman | Nao | - | plausible |
| biblico / masculino | mahana | Sim | brasileiro / intermediario | condition_mismatch |
| biblico / masculino | abah | Nao | - | uncertain |
| biblico / masculino | jaram | Nao | - | uncertain |
| biblico / masculino | hiaherier | Nao | - | artificial |
| biblico / feminino | hatrah | Nao | - | uncertain |
| biblico / feminino | berah | Nao | - | uncertain |
| biblico / feminino | zaah | Nao | - | artificial |
| biblico / feminino | zeluh | Nao | - | artificial |
| biblico / feminino | rezel | Nao | - | uncertain |
| brasileiro / popular | joene | Nao | - | plausible |
| brasileiro / popular | loriceley | Nao | - | artificial |
| brasileiro / popular | marian | Sim | brasileiro / popular | training_match_correct_condition |
| brasileiro / popular | denilla | Nao | - | uncertain |
| brasileiro / popular | livane | Sim | brasileiro / popular | training_match_correct_condition |
| brasileiro / intermediario | jonarda | Nao | - | uncertain |
| brasileiro / intermediario | jamison | Sim | brasileiro / popular | condition_mismatch |
| brasileiro / intermediario | martana | Nao | - | uncertain |
| brasileiro / intermediario | laisa | Sim | brasileiro / popular | condition_mismatch |
| brasileiro / intermediario | romari | Sim | brasileiro / popular | condition_mismatch |
| brasileiro / menos_comum | laudenilson | Sim | brasileiro / popular | condition_mismatch |
| brasileiro / menos_comum | eneildes | Sim | brasileiro / intermediario | condition_mismatch |
| brasileiro / menos_comum | lourice | Sim | brasileiro / popular | condition_mismatch |
| brasileiro / menos_comum | rivonara | Nao | - | uncertain |
| brasileiro / menos_comum | denia | Sim | brasileiro / popular | condition_mismatch |

## Analise de casos problematicos

A revisao abaixo e qualitativa e baseada na aparencia das formas geradas e na categoria registrada no conjunto de treino. Ela nao comprova a origem ou autenticidade dos nomes.

1. **mahana** (biblico / masculino): Correspondencia exata no treino, mas pertence a brasileiro/intermediario, nao a biblico/masculino.
2. **jamison** (brasileiro / intermediario): Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular.
3. **laisa** (brasileiro / intermediario): Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular.
4. **romari** (brasileiro / intermediario): Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular.
5. **laudenilson** (brasileiro / menos_comum): Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular.
6. **eneildes** (brasileiro / menos_comum): Correspondencia exata no treino, mas pertence a brasileiro/intermediario.
7. **lourice** (brasileiro / menos_comum): Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular.
8. **denia** (brasileiro / menos_comum): Correspondencia exata no treino, mas a categoria registrada e brasileiro/popular.
9. **hiaherier** (biblico / masculino): Sequencia longa e pouco natural na leitura; forte indicio de combinacao artificial.
10. **zaah** (biblico / feminino): Forma muito curta e pouco informativa; pode ser percebida como fragmento.
11. **zeluh** (biblico / feminino): Grafia e sonoridade incomuns; baixa plausibilidade aparente.
12. **loriceley** (brasileiro / popular): Forma longa, com combinacao de segmentos pouco natural.

## Interpretacao

O modelo reproduziu exatamente 10 dos 25 nomes gerados que estavam presentes no treino. Somente 2 geracoes corresponderam a nomes associados a mesma categoria solicitada.

O resultado indica que o modelo aprendeu padroes de nomes, mas ainda apresenta dificuldade em separar as condicoes. A categoria de destino deve ser tratada como uma solicitacao probabilistica, nao como uma garantia.

A avaliacao foi feita com uma pequena amostra de 25 geracoes e uma unica configuracao de amostragem. Ela nao permite generalizar a qualidade de todas as geracoes.

## Limitacoes

- A naturalidade foi avaliada visualmente, sem avaliadores externos.
- Nomes ausentes no treino nao foram validados em registros oficiais.
- Correspondencia exata nao demonstra, por si so, memorizacao indevida.
- Uma unica semente de treinamento foi utilizada.
- O conjunto de teste permaneceu fora desta analise.
