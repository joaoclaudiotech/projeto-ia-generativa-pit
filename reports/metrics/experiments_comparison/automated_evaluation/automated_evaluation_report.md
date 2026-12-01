# Relatório da avaliação AUTOMATIZADA dos 100 nomes

> **Atenção: estas notas são heurísticas e automatizadas. NÃO são avaliação humana e não a substituem.** Elas medem a aparência ortográfica e fonotática dos nomes por regras explícitas, não a qualidade real, a existência, a origem ou o significado dos nomes.

Gerado em 2026-12-01 00:35:28 (UTC). Regras: `heuristica-v1`.

## 1. Como as notas foram atribuídas

- Cada nome recebe três notas inteiras de 1 a 5 por regras determinísticas: sem aleatoriedade, sem modelo de linguagem, sem consulta aos dados de treino, validação ou teste, e sem lista externa de nomes.
- A função de nota recebe só o **texto do nome** e a **condição**. Ela não conhece o ID nem o modelo que gerou o nome.
- As notas foram gravadas em `automated_evaluation.csv` **antes** de a chave privada ser aberta. O cruzamento ID → modelo foi feito só em memória e não é gravado em nenhum arquivo.
- SHA-256 do CSV de notas (gravado antes da chave): `5f352807959ac2b065fefb9e6d0ff2704e6217470551cd00b36b8e0ddccec40d`.
- Cada nota parte de 5 (ou de uma base, na adequação) e perde pontos quando uma regra é acionada; o CSV lista as regras de cada nome (`regras_acionadas`).

### Critérios

**Naturalidade** (começa em 5): penaliza comprimento muito curto (1–2 letras) ou muito longo (>10, >13), ausência de vogais, proporção de vogais desequilibrada, 4+ consoantes ou 4+ vogais seguidas, encontros de consoantes improváveis, início ou terminação improváveis (q, j, v, w), repetição de unidade ("lalala") e hífens.

**Grafia** (começa em 5): penaliza caracteres fora de a–z e hífen, hífen mal posicionado, letra repetida 3 vezes, dobros incomuns (ex.: ii, hh), `q` sem `u`, encontros de consoantes fora de uma lista de encontros aceitáveis, 4+ consoantes ou vogais seguidas e nomes de 1–2 letras.

**Adequação à categoria**:

- *Bíblico masculino/feminino* (base 3, neutra: sem fonte confiável não se afirma que um nome é bíblico): soma pontos se a terminação tem aparência de forma transliterada compatível com o gênero indicado, e perde se a terminação é típica do outro gênero ou se o nome tem marcas de estilo brasileiro moderno (k, w, sufixos como -iane, -son). Isto mede **aparência de forma**, não origem bíblica.
- *Brasileiro popular/intermediário/menos comum* (base 3,5): soma pontos se a terminação é comum em português e se o comprimento e o número de grupos de vogais (aproximação de sílabas) ficam dentro de uma faixa esperada para a categoria (popular: 4–7 letras e 2–3 grupos; intermediário: 5–9 e 2–4; menos comum: 6–11 e 3–5); em "popular" penaliza letras raras (k, w, y, x, z). Isto é uma **aproximação estrutural**; a frequência real dos nomes não foi consultada.
- Em todas as condições, a adequação não passa de 1 ponto acima da menor nota entre naturalidade e grafia (um nome que não parece nome não pode ser muito adequado).

## 2. Resultados por modelo

| Modelo | n | Naturalidade | Adequação à categoria | Grafia | Média geral (3 critérios) |
|---|---:|---:|---:|---:|---:|
| transformer_atual | 50 | 4,96 (dp 0,20) | 4,38 (dp 0,83) | 4,96 (dp 0,20) | 4,77 (dp 0,29) |
| transformer_maior | 50 | 5,00 (dp 0,00) | 4,40 (dp 0,78) | 4,98 (dp 0,14) | 4,79 (dp 0,26) |

Valores: média (dp = desvio-padrão amostral). A média geral é a média das três notas de cada nome, depois a média dos nomes.

### Distribuição das notas (contagem de nomes por nota)

| Modelo | Critério | 1 | 2 | 3 | 4 | 5 |
|---|---|---:|---:|---:|---:|---:|
| transformer_atual | Naturalidade | 0 | 0 | 0 | 2 | 48 |
| transformer_atual | Adequação à categoria | 0 | 0 | 11 | 9 | 30 |
| transformer_atual | Grafia | 0 | 0 | 0 | 2 | 48 |
| transformer_maior | Naturalidade | 0 | 0 | 0 | 0 | 50 |
| transformer_maior | Adequação à categoria | 0 | 0 | 9 | 12 | 29 |
| transformer_maior | Grafia | 0 | 0 | 0 | 1 | 49 |

### Poder de discriminação das regras

| Critério | Nota mais frequente | % dos 100 nomes | Notas distintas usadas |
|---|---:|---:|---:|
| Naturalidade | 5 | 98% | 2 |
| Adequação à categoria | 5 | 59% | 3 |
| Grafia | 5 | 97% | 2 |

**Efeito de teto/piso:** em Naturalidade e Grafia, mais de 80% dos nomes recebeu a mesma nota. Nesses critérios as regras quase não distinguem os nomes; as médias e diferenças acima têm pouco poder informativo e não devem ser usadas para comparar os modelos nesses critérios.

## 3. Diferença entre os modelos

Diferença = transformer_atual - transformer_maior (positiva: o primeiro modelo recebeu notas heurísticas médias maiores). O IC95% é uma aproximação normal (Welch) e reflete apenas a variação entre os 50 nomes de cada modelo; **não** mede a validade das regras.

| Critério | Diferença | Erro-padrão | IC95% aproximado |
|---|---:|---:|---|
| Naturalidade | -0,04 | 0,03 | [-0,09; 0,01] |
| Adequação à categoria | -0,02 | 0,16 | [-0,34; 0,30] |
| Grafia | -0,02 | 0,03 | [-0,09; 0,05] |
| Média geral (3 critérios) | -0,03 | 0,05 | [-0,13; 0,08] |

## 4. Resultados por condição (média geral das três notas)

| Condição | n (transformer_atual) | Média (transformer_atual) | dp (transformer_atual) | n (transformer_maior) | Média (transformer_maior) | dp (transformer_maior) | Diferença |
|---|---:|---:|---:|---:|---:|---:|---:|
| biblico\|feminino | 10 | 4,60 | 0,34 | 10 | 4,63 | 0,25 | -0,03 |
| biblico\|masculino | 10 | 4,50 | 0,24 | 10 | 4,60 | 0,21 | -0,10 |
| brasileiro\|intermediario | 10 | 4,97 | 0,11 | 10 | 5,00 | 0,00 | -0,03 |
| brasileiro\|menos_comum | 10 | 4,83 | 0,18 | 10 | 4,90 | 0,22 | -0,07 |
| brasileiro\|popular | 10 | 4,93 | 0,21 | 10 | 4,83 | 0,28 | +0,10 |

As médias por critério e por condição estão em `automated_evaluation_results.json`. Com 10 nomes por modelo e condição, as comparações por condição são exploratórias.

## 5. Leitura dos números (sem declarar vencedor)

- Na média geral das notas heurísticas, a diferença (transformer_atual - transformer_maior) foi -0,03, com IC95% aproximado [-0,13; 0,08].
- Isto descreve **como as regras pontuaram as aparências dos nomes**. Não permite concluir que um modelo é melhor: as regras são heurísticas, não foram validadas contra julgamento humano e podem favorecer padrões que não correspondem à qualidade real.

## 6. Limitações da avaliação automatizada

- **Regras escritas a mão**: as listas de encontros de consoantes, terminações e faixas por categoria foram definidas por conhecimento geral, não validadas empiricamente; outras escolhas razoáveis dariam notas diferentes.
- **Só aparência de forma**: não se verifica se o nome existe, é bíblico, é raro ou frequente, nem seu significado ou origem. Nenhuma referência bíblica ou etimológica foi usada.
- **Adequação bíblica** é a nota mais frágil: terminações e gênero têm muitas exceções; ela mede só semelhança de forma.
- **Adequação brasileira** usa comprimento e número de sílabas como substitutos de popularidade; a frequência real (IBGE) não foi consultada de propósito, para não premiar a memorização de nomes do treinamento.
- **Correlação entre critérios**: algumas regras (por exemplo, encontros de consoantes) afetam mais de uma nota.
- **Efeito de teto/piso**: a escala foi calculada em passos discretos; muitas notas podem se concentrar em poucos valores.
- **Amostra pequena**: 50 nomes por modelo e 10 por condição e modelo.
- **Possíveis vieses**: uma regra pode favorecer sem querer o estilo de um dos modelos (por exemplo, nomes mais curtos). Nenhuma regra usa o modelo, mas isso não elimina o viés.

## 7. Por que isto não substitui a avaliação humana

- Julgar se um nome "parece natural" ou "combina com a categoria" depende de conhecimento cultural e linguístico que regras simples não capturam.
- As regras não foram calibradas com avaliadores humanos, então não se sabe quanto concordam com eles.
- A avaliação humana cega continua necessária para a conclusão acadêmica; estas notas servem como triagem e como segundo olhar descritivo.

## 8. Arquivos

- Notas: `automated_evaluation.csv` (coluna `tipo_avaliacao` = `automatizada`)
- Entrada: `reports/metrics/experiments_comparison/blind_evaluation/avaliacao_cega_100_nomes_EXCEL.csv` (SHA-256 `70ce23d1a638f4357de52266dafb0d0582bbf63ee04562942db8632cdfc3c414`)
- Chave: `reports/metrics/experiments_comparison/blind_evaluation/CHAVE_PRIVADA_modelos.json` (SHA-256 `8cec71557727ba265ddb69352c7c94d7616308cdcfaeb8792ad4f0e7692862bb`); conteúdo não reproduzido
