# Instruções da avaliação humana cega

Você vai dar notas de 1 a 5 a **100 nomes gerados por dois modelos**, sem saber qual modelo gerou cada nome. O objetivo é comparar a percepção humana sobre os nomes, e isso só vale se o "cego" for mantido do início ao fim.

## Antes de começar (regras do cego)

1. **Não abra a chave privada** (`CHAVE_PRIVADA_modelos.json`) enquanto não terminar todas as notas. Ela liga cada ID ao modelo que o gerou.
2. **Não abra outros arquivos que mostram os nomes por modelo**: `comparison_summary.json`, `generation_quality_comparison.json`, `larger_transformer.json`, os relatórios de `reports/metrics/` ligados às gerações, o MLflow e as gerações de exemplo dos treinamentos. Eles podem revelar qual modelo gera quais nomes.
3. **Não tente adivinhar** qual modelo gerou cada nome, nem agrupe os nomes por "estilo". Avalie cada nome sozinho.
4. **Avalie sem consultar a lista de treinamento.** O nome não precisa existir de verdade para receber nota alta, nem um nome real recebe nota alta só por existir (veja os critérios).
5. Se possível, faça a avaliação em uma ou duas sessões seguidas e **não volte para mudar notas** depois de ver padrões. Se mudar uma nota por engano de digitação, tudo bem; não mude por "estratégia".

## Qual arquivo preencher

Preencha **uma cópia**, nunca o arquivo original:

- Use `avaliacao_cega_100_nomes_EXCEL.csv`. Ele já está pronto para abrir no Excel em português (separador `;`).
- O arquivo `avaliacao_cega_100_nomes.csv` é o original e **não deve ser alterado**.

## Como preencher no Excel

1. Abra `avaliacao_cega_100_nomes_EXCEL.csv` com um duplo clique (ou pelo Excel, em **Arquivo > Abrir**). As 7 colunas devem aparecer separadas: `id`, `condition`, `generated_name`, `naturalidade_1a5`, `adequacao_categoria_1a5`, `grafia_1a5`, `observacoes`.
2. Para cada linha, digite um número **inteiro de 1 a 5** nas três colunas de nota. Não use decimais (3,5), texto ou células em branco.
3. A coluna `observacoes` é **opcional**: use para comentários como "parece abreviação" ou "difícil de pronunciar". Evite `;` nos comentários.
4. **Não altere** as colunas `id`, `condition` e `generated_name`, nem a ordem das linhas e dos cabeçalhos. Não apague linhas.
5. Se quiser filtrar por condição para avaliar um grupo de cada vez, use o filtro do Excel. **Não use "Classificar"/ordenar**, pois um erro pode desalinhar as notas de seus nomes.
6. Ao terminar, salve com **Arquivo > Salvar como** e escolha o tipo **CSV UTF-8 (delimitado por vírgulas)**. Use o mesmo nome do arquivo ou `avaliacao_cega_100_nomes_PREENCHIDA.csv`. Mesmo o Excel em português costuma gravar com `;`; o script de análise aceita `;` e `,`. O importante é escolher **UTF-8**, para preservar acentos.
7. Responda "Sim" se o Excel avisar que alguns recursos serão perdidos ao salvar em CSV.

## Escala de 1 a 5 (vale para os três critérios)

| Nota | Significado |
|---:|---|
| 1 | Muito ruim |
| 2 | Ruim |
| 3 | Regular |
| 4 | Bom |
| 5 | Muito bom |

Use a escala inteira. Se todo nome receber 3 ou 4, a avaliação perde poder de comparação; use 1 e 5 quando fizerem sentido.

## Os três critérios

### 1. Naturalidade (`naturalidade_1a5`)
**Pergunta:** o nome parece plausível e natural, como um nome que uma pessoa poderia ter?

- 5: soa claramente como um nome de pessoa, fluido e fácil de pronunciar.
- 3: possível, mas estranho ou pouco usual.
- 1: não parece um nome (sequência de letras arbitrária, difícil de pronunciar).

Avalie a plausibilidade, não a existência. Um nome inventado mas plausível pode receber nota alta; um nome real mas muito estranho pode receber nota baixa.

### 2. Adequação à categoria (`adequacao_categoria_1a5`)
**Pergunta:** o nome combina com a condição indicada na coluna `condition`?

As condições são:

- `biblico|masculino`: nome que pareceria de um personagem bíblico masculino.
- `biblico|feminino`: nome que pareceria de um personagem bíblico feminino.
- `brasileiro|popular`: nome brasileiro muito comum.
- `brasileiro|intermediario`: nome brasileiro conhecido, mas de uso moderado.
- `brasileiro|menos_comum`: nome brasileiro raro ou pouco frequente.

Escala: 5 = combina muito bem com a categoria; 3 = ambíguo ou combina em parte; 1 = não combina com a categoria (por exemplo, um nome claramente de outro estilo ou do outro gênero).

Julgue a categoria **pela condição escrita na linha**, não pelo que você acha que o nome "deveria" ser.

### 3. Grafia (`grafia_1a5`)
**Pergunta:** a escrita parece coerente, legível e plausível?

- 5: grafia limpa, com combinações de letras plausíveis em português ou na tradição do nome.
- 3: grafia aceitável, mas com combinações incomuns.
- 1: grafia incoerente (letras repetidas sem sentido, sequências impossíveis, nome cortado ou incompleto).

Naturalidade é "parece um nome?", grafia é "está bem escrito?". Um nome pode ter boa grafia e ser pouco natural, ou o contrário.

## Observações (opcional)

A coluna `observacoes` pode ficar vazia. Use-a para registrar problemas específicos (repetição, nome incompleto, grafia estranha, parece de outra categoria). Esses comentários também ajudam na análise qualitativa e na defesa.

## Depois de preencher

1. Salve o arquivo preenchido (veja o passo 6 acima).
2. Só então a chave privada poderá ser usada, pelo script de análise `src/evaluation/analyze_blind_evaluation.py`. **Você não precisa abri-la.**
3. O script confere se todos os 100 IDs estão presentes, se todas as notas obrigatórias estão preenchidas e se estão entre 1 e 5. Se algo faltar, ele lista os problemas e **não gera resultados**; você corrige o CSV e roda de novo.
4. O script não descarta avaliações nem altera notas. Ele também não declara um vencedor: ele apresenta médias, desvios e diferenças. A interpretação é sua.

## Resumo rápido

- Notas inteiras de 1 a 5 em **naturalidade**, **adequação à categoria** e **grafia**.
- `observacoes` é opcional.
- **Sem abrir a chave privada** nem os arquivos de gerações por modelo.
- Salvar como **CSV UTF-8**.
- Avaliar uma cópia; nunca editar o original.
