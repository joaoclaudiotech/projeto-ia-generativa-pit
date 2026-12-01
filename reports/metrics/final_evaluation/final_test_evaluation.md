# Avaliação final no conjunto de teste

- **Execução:** 2026-12-01 02:46:09 UTC (2026-11-30 23:46, horário de Brasília). Execução única.
- **Decisão prévia:** [`reports/model_selection_decision.md`](../../model_selection_decision.md), registrada antes desta avaliação. SHA-256 do documento no momento da execução: `daa6d3be…c09b`.
- **Resultado bruto:** [`final_test_evaluation.json`](final_test_evaluation.json)

## 1. Checkpoint avaliado

| Item | Valor |
|---|---|
| Caminho | `models/experiments_v2/transformer_lr_1e-3_v2.pt` |
| SHA-256 | `b08406b01f6bf3c5dbbae6d28c4e770db092a08111cc9f987212c12a3c80a853` |
| Arquitetura | d_model 32, 4 heads, 2 camadas, contexto 32, dropout 0,1 (desligado na avaliação) |
| Parâmetros | 28.836 |
| Época / learning rate / seed | 11 / 0,001 / 42 |

Nenhum outro checkpoint foi avaliado no teste nesta etapa.

## 2. Conjunto de teste

| Item | Valor |
|---|---|
| Arquivo | `data/curated/names_test.parquet` |
| SHA-256 | `bdaff97d3760e8919341fd6311c41807de675285efa68e962bd24ec557e9779c` |
| Exemplos avaliados | 13.102 (13.065 nomes distintos) |
| Tokens-alvo avaliados | 105.594 (sem PAD e sem o token de condição) |
| Nomes em comum com treino / validação | 0 / 0 |

Exemplos por condição: bíblico|masculino 162, bíblico|feminino 16, brasileiro|popular 4.357, brasileiro|intermediario 4.375, brasileiro|menos_comum 4.192.

## 3. Resultados

| Métrica | Teste | Validação (época 11, referência) |
|---|---:|---:|
| Token loss | **1,990445** | 1,984815 |
| Macro loss | **2,050700** | 2,052469 |

| Condição | Loss no teste | Loss na validação | n no teste |
|---|---:|---:|---:|
| bíblico\|masculino | 2,155909 | 2,0994 | 162 |
| bíblico\|feminino | 2,025192 | 2,0994 | 16 |
| brasileiro\|popular | 1,969048 | 1,9649 | 4.357 |
| brasileiro\|intermediario | 2,036087 | 2,0371 | 4.375 |
| brasileiro\|menos_comum | 2,067265 | 2,0615 | 4.192 |

Tempo da avaliação: 0,56 s em CPU.

### Leitura

- A macro loss de teste (2,0507) ficou praticamente igual à de validação (2,0525), com diferença de −0,0018. A token loss subiu 0,0056. Não há sinal de que a escolha pela validação tenha superestimado o desempenho.
- As três condições brasileiras, que têm milhares de exemplos, variam menos de 0,006 entre validação e teste.
- As condições bíblicas variam mais (+0,057 no masculino e −0,074 no feminino). Isso é esperado com 162 e 16 exemplos. O valor de bíblico|feminino se apoia em apenas 16 nomes e não deve ser interpretado isoladamente.
- A loss é a entropia cruzada por caractere. Ela mede quão bem o modelo prevê os nomes reais do teste, não a qualidade ou a adequação dos nomes gerados.

## 4. Procedimento

1. Antes desta execução, foi verificado que este checkpoint não tinha avaliação de teste registrada. Os relatórios v2 indicam `test_dataset_loaded: false`, e as tags do MLflow indicam `test_set_used: false`.
2. Foi usado o script `src/evaluation/final_test_evaluation.py`. Ele não reimplementa a métrica: chama `evaluate` de `src/training/train_transformer.py`, a mesma função usada na validação dos experimentos v2 e no teste do Transformer original. Também usa `NamesDataset` e `collate_batch` de `src/data/dataset.py`, batch 128, sem embaralhamento, em CPU, com o modelo em modo eval e `torch.no_grad`.
3. Travas do script:
   - o SHA-256 do checkpoint precisa ser o aprovado;
   - os IDs de condição precisam coincidir com os do tokenizer;
   - o arquivo de teste precisa ter 13.102 linhas, todas do split de teste, e nenhum nome em comum com treino ou validação;
   - a decisão precisa estar registrada;
   - o JSON de saída é criado em modo exclusivo, então o script aborta se a avaliação já existir.
4. Sanidade antes do teste: o mesmo procedimento, aplicado ao split de **validação** (sem gravar nada), reproduziu exatamente a macro loss registrada no treino: 2,0524691200, diferença 0,0.
5. A avaliação de teste foi executada uma única vez. Não houve treino, geração de amostras, ajuste de hiperparâmetros nem avaliação de outros checkpoints.

**Não execute** `src/training/train_transformer.py` para reavaliar: ele retreina e sobrescreve `models/transformer_best.pt` e `reports/metrics/transformer_training.json`.

## 5. Limitações

- Única seed de treino: não há intervalo de variação entre treinos para esta métrica.
- Não foi calculado intervalo de confiança para a loss de teste.
- As métricas das condições bíblicas, sobretudo bíblico|feminino com n = 16, são estatisticamente frágeis.
- A divisão dos dados não é estratificada.
- A loss de teste não mede a qualidade, a originalidade nem a aderência dos nomes gerados à categoria. A análise qualitativa indicou controle condicional fraco.
- O modelo não tem convergência comprovada; o resultado vale para o checkpoint da época 11.
- A partir deste ponto o conjunto de teste está "gasto": qualquer novo ajuste guiado por este resultado invalidaria a avaliação como estimativa independente.
