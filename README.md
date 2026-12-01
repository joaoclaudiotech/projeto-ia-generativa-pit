# Gerador Condicional de Nomes (MiniGPT)

Projeto integrador do 3º período do curso Superior de Tecnologia em Inteligência Artificial da Faculdade PIT. Ele integra as disciplinas de Big Data, Engenharia de Dados, MLOps e Redes Neurais/Deep Learning.

Aluno: João Cláudio

## 1. Objetivo e funcionamento

O projeto constrói **do zero**, em PyTorch e em CPU, um pequeno modelo de linguagem (MiniGPT) que gera nomes próprios caractere por caractere, condicionados a uma categoria:

| Condição | Origem dos nomes de treino |
|---|---|
| `biblico\|masculino` | Theographic Bible Metadata (gênero masculino) |
| `biblico\|feminino` | Theographic Bible Metadata (gênero feminino) |
| `brasileiro\|popular` | IBGE Censo 2022, frequência ≥ 95 |
| `brasileiro\|intermediario` | IBGE Censo 2022, 35 ≤ frequência < 95 |
| `brasileiro\|menos_comum` | IBGE Censo 2022, frequência < 35 |

A sequência de entrada do modelo é `<bos> <condição> n o m e <eos>`. O usuário escolhe a condição na interface ou na API. O token de condição é o primeiro token do contexto, e a rede amostra os caracteres seguintes até produzir `<eos>`. A escolha da categoria é uma regra determinística da aplicação. A rede neural só gera os caracteres.

Nenhum modelo pré-treinado nem API comercial é usado. Os nomes gerados são sintéticos: podem coincidir com nomes reais do treino ou ser combinações inéditas, e sua existência ou autenticidade não é garantida.

## 2. Arquitetura

Visão geral dos componentes, da origem dos dados até a aplicação:

| Componente | Onde está | Seção |
|---|---|---|
| Camadas RAW → PROCESSED → CURATED | `data/raw/`, `data/processed/`, `data/curated/` | 3 |
| Pipeline de preparação (estágio DVC `prepare_data`) | `src/data/prepare_data.py`, `dvc.yaml` | 3.2 e 7.2 |
| Tokenizer por caractere (estágio DVC `build_tokenizer`) | `src/data/tokenizer.py`, `data/processed/tokenizer.json` | 7.2 |
| Baseline bigrama condicional | `src/models/bigram.py`, `src/training/train_bigram.py` | 4.1 |
| Transformer causal (modelo oficial) | `src/models/transformer.py`, `models/experiments_v2/transformer_lr_1e-3_v2.pt` | 2 e 5 |
| Inferência (temperatura e top-k) | `src/models/inference.py` | 8.1 |
| API FastAPI e interface web | `src/api/main.py`, `src/api/static/index.html` | 8.1 |
| Docker (só inferência) | `Dockerfile`, `.dockerignore`, `requirements-api.txt` | 7.4 |

| Item | Modelo oficial |
|---|---|
| Tipo | Transformer causal decoder-only por caractere, condicionado por token de categoria |
| `d_model` / heads / camadas | 32 / 4 / 2 |
| Contexto / dropout | 32 tokens / 0,1 |
| Vocabulário | 36 tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`, 5 tokens de condição, `-` e `a`–`z` |
| Parâmetros | 28.836 |

A atenção usa máscara causal. Cada bloco tem atenção multi-cabeça, feed-forward, conexões residuais e LayerNorm (`src/models/transformer.py`). A loss é a entropia cruzada do próximo caractere. O PAD é ignorado, e a previsão do token de condição não entra na loss. No treino, a loss de cada nome é ponderada pelo inverso da frequência da sua condição, para equilibrar as categorias. A métrica de seleção é a **macro loss**: a média simples das losses das 5 condições.

## 3. Dados

### 3.1 Fontes, proveniência e licenças

Detalhes, hashes SHA-256 e atribuições estão em [`data/manifest.json`](data/manifest.json). Os hashes abaixo conferem com os arquivos de `data/raw/`.

**Theographic Bible Metadata** (Robert Rouse e colaboradores), obtido pela Free Use Bible API
- Arquivo: `data/raw/theographic_people.json`, com 3.067 registros; 1.796 foram usados depois da limpeza.
- URL de origem: https://bible.helloao.org/api/d/theographic/people.json
- Projeto original: https://github.com/robertrouse/theographic-bible-metadata
- SHA-256: `d7200cc23330d3f53f6c6d1acf4a510d3f6be432e9bcd71f43c26373483fdafc`
- Licença: **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/). Ela está declarada no próprio arquivo bruto (`dataset.licenseUrl`) e no manifesto. Exige atribuição e que derivados sejam compartilhados pela mesma licença.

**IBGE — Nomes no Brasil, Censo 2022**, compilação de Gabriel Lobo (@olob0)
- Arquivo: `data/raw/ibge_name_ranking.parquet`, com 330.059 registros (nomes e sobrenomes); 128.458 nomes foram usados.
- URL da compilação: https://huggingface.co/datasets/olob0/ibge-nomes-no-brasil-2022
- Fonte original: https://censo2022.ibge.gov.br/nomes/
- SHA-256: `635691d3ce52eb59c242ecb886dbaab62b4b42e6bed4b4f1766f8c6725636c64`
- Licença: o manifesto registra "CC BY 4.0 (compilação)" e a nota de que os dados originais do IBGE seriam de domínio público. **Essa informação não foi verificada de forma independente** (o arquivo `.parquet` não traz licença embutida) e precisa ser confirmada na página da compilação e na política do IBGE.

**Uso e redistribuição dos dados.** Este repositório **não publica** os dados brutos nem os derivados: eles ficam fora do Git e só no DVC local.
- Não se afirma aqui que os dados derivados possam ser redistribuídos livremente. Eles combinam uma fonte CC BY-SA 4.0 com uma compilação cuja licença ainda não foi confirmada.
- Antes de qualquer publicação (por exemplo, num remote DVC público), é preciso confirmar a licença da compilação do IBGE e respeitar a atribuição e o compartilhamento pela mesma licença exigidos pela fonte Theographic.
- Este texto não é uma análise jurídica.

### 3.2 Pipeline (RAW → PROCESSED → CURATED)

Script: `src/data/prepare_data.py`. O processamento é em batch e determinístico.

1. **RAW** (`data/raw/`): arquivos originais, sem alteração.
2. **Limpeza e normalização**:
   - Unicode NFC, remoção de espaços nas pontas e de espaços repetidos, `casefold`.
   - Bíblicos: só registros `isProperName`. São excluídos descrições não pessoais ("mother of …", "pharaoh", "holy spirit") e registros sem gênero reconhecido. Só o primeiro nome é mantido.
   - IBGE: só `name_type = given` (sobrenomes excluídos), classificados pelos limites de frequência da seção 1.
3. **Deduplicação**:
   - Bíblicos: por (nome, gênero). Dos 3.042 registros de nomes próprios, 14 foram excluídos e 1.232 duplicatas removidas, restando 1.796.
   - IBGE: por nome, restando 128.458.
4. **PROCESSED** (`data/processed/names_processed.{csv,parquet}`): 130.254 registros e 129.837 nomes distintos.
   - 413 nomes distintos aparecem em mais de uma condição: 409 em duas e 4 em três. Por exemplo, um nome bíblico que também consta no IBGE.
   - Esses nomes geram 417 registros a mais que o número de nomes distintos (409 × 1 + 4 × 2 = 417 = 130.254 − 129.837).
   - Os números 413 e 417 contam coisas diferentes (nomes e registros excedentes) e são ambos corretos.
5. **CURATED** (`data/curated/names_{train,validation,test}.{csv,parquet}`): divisão em treino, validação e teste.

Todos os nomes finais usam só `a`–`z` e `-`. O maior tem 21 caracteres.

### 3.3 Divisão treino / validação / teste

Regra implementada em `assign_split` (`src/data/prepare_data.py`):
- calcula-se o SHA-256 de `"42:<nome normalizado>"`, em que 42 é a seed;
- os 8 primeiros dígitos hexadecimais, módulo 100, definem um bucket;
- bucket < 80 vai para treino, < 90 para validação e o restante para teste.

A atribuição é feita uma vez por nome normalizado (`name_key`), e todos os registros desse nome herdam o mesmo conjunto. O objetivo é impedir que o mesmo nome apareça em mais de um conjunto. Isso importa porque 413 nomes aparecem em mais de uma condição: com uma divisão por registro, o mesmo nome poderia estar no treino e no teste.

A ausência de sobreposição foi verificada pelo script, que aborta se um nome cair em dois conjuntos, por `tests/test_dataset.py` e por uma recontagem independente: 0 nomes em comum em treino × validação, treino × teste e validação × teste.

| Condição | Treino | Validação | Teste |
|---|---:|---:|---:|
| bíblico\|masculino | 1.315 | 169 | 162 |
| bíblico\|feminino | 119 | 15 | 16 |
| brasileiro\|popular | 34.368 | 4.347 | 4.357 |
| brasileiro\|intermediario | 34.891 | 4.417 | 4.375 |
| brasileiro\|menos_comum | 33.351 | 4.160 | 4.192 |
| **Total** | **104.044** | **13.108** | **13.102** |

**A divisão não é estratificada.** As proporções por condição resultam do hash, não de uma amostragem por condição.

**Limitação em relação à rubrica.** A rubrica (`rubrica.md`, item "Qualidade / splits / leakage") cita como evidência esperada "relatórios/scripts de split estratificado sem vazamento". Esta divisão **não atende** à parte "estratificado". Ela atende à parte "sem vazamento" por outra estratégia: o agrupamento por nome.

Por que a divisão foi mantida:
- todos os experimentos, os checkpoints, a seleção do modelo oficial e a avaliação única no teste foram feitos com esta divisão;
- refazê-la agora invalidaria esses resultados e exigiria uma nova avaliação no teste.

Consequências:
- as condições raras ficam com poucos exemplos e proporções sensíveis ao acaso do hash;
- bíblico|feminino tem 119 nomes no treino, 15 na validação e 16 no teste. As métricas dessa condição têm alta variância;
- nas três condições brasileiras e em bíblico|masculino, as proporções ficaram próximas de 80/10/10.

**Pendência:** confirmar com o professor se a divisão agrupada por nome, adotada para evitar vazamento, é aceita como alternativa à estratificação.

### 3.4 Os cinco Vs e o processamento em lote

Os números abaixo foram conferidos nos arquivos de `data/` e em `reports/metrics/dataset_summary.json`.

| V | Neste projeto |
|---|---|
| **Volume** | Fontes brutas: 3.067 registros no JSON da Theographic e 330.059 linhas no Parquet do IBGE (2,2 MB no total). Dataset processado: 130.254 registros e 129.837 nomes distintos, sendo 1.796 da Theographic e 128.458 do IBGE. Por condição: bíblico masculino 1.646, bíblico feminino 150, brasileiro popular 43.072, intermediário 43.683 e menos comum 41.703. É um volume pequeno, que cabe em memória e é processado em CPU. |
| **Velocidade** | Os dados são estáticos: um snapshot do Censo 2022 e um conjunto de metadados bíblicos. Foram coletados uma vez e processados **em lote** por `prepare_data.py`. Não há streaming nem ingestão em tempo real. |
| **Variedade** | Duas fontes com formatos diferentes: JSON (Theographic), com nome, gênero e marcação de nome próprio, e Parquet (IBGE), com nome, tipo, frequência e ranking. Elas são unificadas no esquema `theme, profile, name, source, frequency, rank, name_key, split`, com 2 temas e 5 condições. As saídas ficam em CSV e Parquet, nas camadas RAW, PROCESSED e CURATED. Os nomes bíblicos estão em grafia inglesa; os do IBGE, em português. |
| **Veracidade** | Proveniência, licenças e SHA-256 dos arquivos brutos estão em `data/manifest.json`; os hashes conferem com os arquivos atuais. Normalização: Unicode NFC, espaços e casefold. Há deduplicação e validações no script (sem nomes vazios ou nulos; aborta se houver vazamento). As saídas são versionadas por hash no DVC. Limitações: os nomes bíblicos dependem da extração do primeiro nome e da marcação de gênero da fonte. A frequência do IBGE só representa a popularidade no Censo 2022. Os limites popular, intermediário e menos comum são decisões deste projeto. Não há um relatório de qualidade dedicado além de `dataset_summary.json` e dos testes. |
| **Valor** | Os dados fornecem pares (condição, nome) suficientes para treinar e validar um gerador de nomes condicionado por categoria e comparar o modelo com um baseline, com proveniência rastreável, para uso acadêmico; a redistribuição depende de confirmação de licença (seção 3.1). A condição bíblico feminino tem poucos exemplos, o que limita o valor dos dados para essa categoria. |

**Por que processamento em lote.**
- As fontes não mudam em tempo real: o Censo e os metadados bíblicos são publicados como versões fechadas.
- Um único processamento determinístico, com seed e hash fixos, gera sempre as mesmas camadas e a mesma divisão. Isso é necessário para que experimentos, checkpoints e a avaliação no teste continuem comparáveis.
- Cada etapa (RAW → PROCESSED → CURATED) pode ser validada e rastreada pelos hashes do manifesto e do DVC antes do treino.
- Um pipeline de streaming acrescentaria filas, estado e monitoramento sem benefício para dados estáticos de cerca de 130 mil registros.

## 4. Experimentos

Todos os números abaixo vêm de `reports/metrics/` e estão consolidados em [`reports/experiment_comparison.md`](reports/experiment_comparison.md).

### 4.1 Baseline: bigrama condicional

`src/models/bigram.py` e `src/training/train_bigram.py`: uma tabela P(próximo caractere | caractere atual, condição), com 6.480 parâmetros, AdamW e LR 0,01. Melhor macro loss de validação: **2,426722** (época 3).

### 4.2 Transformer original

`src/training/train_transformer.py` (LR 3e-4, 12 épocas). Melhor macro loss de validação: 2,087393, na época 12, que é a última. Checkpoint histórico: `models/transformer_best.pt`.

### 4.3 Learning rate

| Protocolo | LR 1e-2 | LR 1e-3 | LR 1e-4 |
|---|---:|---:|---:|
| v1, preliminar (6 épocas) | 2,171993 | 2,093671 | 2,203759 |
| **v2, controlado (até 12 épocas)** | 2,103115 (época 10) | **2,052469 (época 11)** | 2,135856 (época 12) |

O protocolo v1 é histórico: as execuções não reiniciaram o gerador de embaralhamento e não devem ser misturadas ao ranking v2.

O **v2** (`src/training/experiment_lr_v2.py`) usou:
- os mesmos pesos iniciais (hash `21fffd87…`) e a mesma ordem de batches para as três taxas;
- AdamW, weight decay 0,01, gradient clipping e parada antecipada com patience 4;
- apenas treino e validação; o conjunto de teste não foi carregado.

### 4.4 Arquitetura e ablação

`src/training/experiment_architecture_ablation.py`, LR 1e-3, seed 42, sem o conjunto de teste.

| Experimento | Parâmetros | Macro loss de validação | Melhor época |
|---|---:|---:|---:|
| Transformer maior (d_model 48, 3 camadas) | 89.940 | 2,016554 | 12 (última) |
| Ablação sem condição (token de condição substituído por um token fixo) | 28.836 | 2,105496 | 11 |

Ressalvas:
- O modelo maior obteve a menor loss de validação, mas o melhor resultado ocorreu na última época, ainda melhorando. A convergência não está demonstrada.
- A ablação ficou pior que o v2 condicionado (2,105 contra 2,052). Isso é compatível com alguma contribuição do sinal de categoria, mas não é prova causal: as inicializações são diferentes e houve uma seed só.

## 5. Checkpoint oficial

| Item | Valor |
|---|---|
| Arquivo | `models/experiments_v2/transformer_lr_1e-3_v2.pt` |
| SHA-256 | `b08406b01f6bf3c5dbbae6d28c4e770db092a08111cc9f987212c12a3c80a853` |
| Época / LR / seed | 11 / 0,001 / 42 |
| Macro loss de validação | 2,052469 |

A decisão está registrada em [`reports/model_selection_decision.md`](reports/model_selection_decision.md) e foi tomada **antes** de qualquer avaliação desse checkpoint no teste.

O modelo oficial **não** é o de menor loss de validação absoluta; o maior teve 2,016554. Ele foi escolhido por:
- vir de um protocolo controlado;
- ter a melhor época antes da última;
- ter cerca de 3,1 vezes menos parâmetros;
- a avaliação automatizada não ter mostrado vantagem do modelo maior;
- oferecer o melhor equilíbrio entre evidência, simplicidade e reprodutibilidade.

## 6. Resultados finais

O conjunto de teste foi usado **uma única vez** para o checkpoint oficial, por `src/evaluation/final_test_evaluation.py`. Esse script reutiliza a mesma função `evaluate` da validação e se recusa a rodar novamente se o resultado já existir. Resultados em [`reports/metrics/final_evaluation/`](reports/metrics/final_evaluation/final_test_evaluation.md).

| Métrica | Validação (época 11) | Teste |
|---|---:|---:|
| Macro loss | 2,052469 | **2,050700** |
| Token loss | 1,984815 | **1,990445** |

| Condição (teste) | Bigrama | Transformer oficial | n |
|---|---:|---:|---:|
| bíblico\|masculino | 2,375313 | 2,155909 | 162 |
| bíblico\|feminino | 2,491777 | 2,025192 | 16 |
| brasileiro\|popular | 2,358195 | 1,969048 | 4.357 |
| brasileiro\|intermediario | 2,393431 | 2,036087 | 4.375 |
| brasileiro\|menos_comum | 2,406674 | 2,067265 | 4.192 |
| **Macro** | **2,405078** | **2,050700** | 13.102 |
| **Token** | **2,371120** | **1,990445** | 105.594 tokens |

**Comparação com o baseline.** As duas avaliações usam:
- o mesmo arquivo de teste (`data/curated/names_test.parquet`, não modificado desde antes do treino do bigrama);
- a mesma classe de dataset;
- a mesma definição de token loss e de macro loss. O código de `evaluate` e de `calculate_sample_losses` é idêntico nos dois scripts; só muda a forma de rotular as condições.

O Transformer oficial reduziu a macro loss de teste em 0,354 (−14,7%) e a token loss em 0,381 (−16,1%) em relação ao bigrama, e foi melhor nas 5 condições. Os números do bigrama são históricos: ele não foi reavaliado. Nenhum resultado de teste foi usado para escolher ou ajustar modelos.

O Transformer original (`transformer_best.pt`) também tem um resultado de teste histórico, macro 2,082083. Ele foi gerado automaticamente ao fim do seu treino e não foi usado na seleção.

### 6.1 Avaliação qualitativa e automatizada

- **Qualitativa** ([`reports/qualitative_analysis_v2.md`](reports/qualitative_analysis_v2.md)): 25 nomes (5 por condição), revisados visualmente pelo autor, sem avaliadores externos.
  - 10/25 são cópias exatas de nomes do treino.
  - Só 2/25 correspondem a nomes da categoria pedida; 8 pertencem a outra categoria.
  - 4 nomes têm aparência artificial.
  - **O controle condicional é fraco**: a categoria funciona como uma tendência probabilística, não como garantia.
- **Automatizada** (`reports/metrics/experiments_comparison/automated_evaluation/`): notas por **regras heurísticas determinísticas**. **Não é avaliação humana.**
  - Média geral: 4,77 para o modelo oficial e 4,79 para o maior; diferença −0,03, IC95% aproximado [−0,13; 0,08]. Não há vencedor demonstrado.
  - Efeito teto forte: em Naturalidade 98% dos nomes receberam a mesma nota, e em Grafia 97%.
  - A adequação bíblica e a brasileira são aproximações por forma, não por origem ou frequência real.
- **Avaliação humana cega:** os arquivos foram preparados (100 nomes), mas **a avaliação humana ainda não foi realizada**.

## 7. MLOps

### 7.1 MLflow

Há 6 execuções em dois experimentos: "MiniGPT - LR historicos preliminares" (v1) e "MiniGPT - Learning Rates Controlados v2" (v2). Cada execução tem parâmetros, métricas por época e artefatos: checkpoint, manifesto, tokenizer, requirements, código e JSON de métricas. As execuções foram **importadas depois do treino** a partir dos JSONs e checkpoints, por `src/tracking/import_*.py`; não foram registradas ao vivo. O baseline, o Transformer original, o modelo maior e a ablação não estão no MLflow.

O banco (`mlflow.db`) e os artefatos (`mlruns/`) ficam só na máquina local e são ignorados pelo Git. Resumos versionados: `reports/metrics/mlflow_import_summary*.json`. Para abrir a interface:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Depois, acesse http://127.0.0.1:5000.

### 7.2 DVC: versionamento e pipeline de dados

Os arquivos de dados ficam fora do Git e são versionados pelo DVC 3.67.1. Dois mecanismos convivem:

- **`data/raw.dvc`**: ponteiro que versiona os 2 arquivos brutos de `data/raw/`, a entrada do pipeline.
- **`dvc.yaml`**: declara o pipeline de dados, com dois estágios:

| Estágio | Comando | Dependências | Saídas |
|---|---|---|---|
| `prepare_data` | `python src/data/prepare_data.py` | `src/data/prepare_data.py`, `data/raw/theographic_people.json`, `data/raw/ibge_name_ranking.parquet` | `data/processed/names_processed.csv`, `data/processed/names_processed.parquet`, `data/curated/` (6 arquivos); métrica `reports/metrics/dataset_summary.json` (`cache: false`, continua no Git) |
| `build_tokenizer` | `python src/data/tokenizer.py` | `src/data/tokenizer.py`, `data/curated/names_{train,validation,test}.parquet` | `data/processed/tokenizer.json` (`cache: false`, continua no Git) |

- **`dvc.lock`**: registra o MD5 e o tamanho de cada dependência e saída. Esses hashes são os mesmos dos ponteiros antigos e dos arquivos oficiais.
- **Migração.** Antes, `data/curated.dvc` e `data/processed/names_processed.{csv,parquet}.dvc` versionavam essas saídas de forma independente. Eles foram removidos com `dvc remove`, sem `--outs` (sem apagar dados), porque as saídas passaram a ser geridas pelo estágio `prepare_data`. O lock foi gerado com `dvc commit`, sem executar os scripts.
- **O pipeline não contém treino, avaliação, geração de nomes nem checkpoints.** É um pipeline de **preparação de dados**, não um pipeline completo de treino e implantação. Os scripts de treino e avaliação são executados à parte (seção 8.3), e os checkpoints são versionados no Git.

**Cache e remote.**
- O **cache** (`.dvc/cache/`, local e fora do Git) guarda o conteúdo dos arquivos, endereçado por hash.
- Um **remote** é uma segunda cópia desse cache, de onde outra pessoa ou máquina pode recuperar os dados com `dvc pull`.

Comandos:

```powershell
.\.venv\Scripts\dvc.exe status
```

Esse comando compara os arquivos com o `dvc.lock`. Se tudo estiver em dia, responde "Data and pipelines are up to date."

```powershell
.\.venv\Scripts\dvc.exe repro
```

Esse comando só executa os estágios cujas dependências mudaram. Se nada mudou, não executa nada. Quando executa, **apaga e regenera** `data/processed` e `data/curated` (e reescreve `dataset_summary.json` e `tokenizer.json`). **Ele não treina nem avalia modelos**, porque o pipeline só contém os dois estágios de dados.

**Reprodutibilidade comprovada.** Os dois scripts foram executados numa cópia isolada do projeto, a partir dos arquivos de `data/raw/`. Os 10 artefatos gerados (2 processed, 6 curated, `tokenizer.json` e `dataset_summary.json`) saíram **idênticos byte a byte** aos oficiais: mesmo MD5 e mesmo SHA-256. Isso inclui o Parquet de teste usado na avaliação final.

Essa comprovação vale para o ambiente em que foi feita:
- Windows;
- Python 3.13.17;
- pandas 3.1.1;
- pyarrow 26.0.1;
- DVC 3.67.1.

Em outro sistema operacional ou com outras versões, o conteúdo deve ser o mesmo, mas os bytes podem mudar (metadados do Parquet, fim de linha dos CSV); isso não foi testado.

### 7.3 Backup local do DVC

Existe um remote **local**, `local_storage`, em `C:\dvc-storage\ia-generativa-pit`, fora da pasta do projeto e do OneDrive.
- Ele está configurado em `.dvc/config.local`, que é ignorado pelo Git. O `.dvc/config` versionado continua vazio.
- O backup recebeu os **12 objetos** do cache (**25.220.514 bytes**) e está sincronizado com o cache: `dvc status -c -r local_storage` responde "Cache and remote 'local_storage' are in sync."
- A recuperação foi validada num repositório temporário isolado, com cache vazio e só os ponteiros. O `dvc pull` recuperou os 10 arquivos de dados com MD5 e SHA-256 idênticos aos oficiais.

Limitações:
- O backup está **no mesmo disco físico (C:)** do projeto. Protege contra apagar ou corromper a pasta do projeto, mas **não contra falha do disco** ou perda da máquina.
- A configuração do remote é local e **não é compartilhada pelo Git**.
- **Não existe remote público nem remoto externo configurado.** Num clone novo, `dvc pull` só funciona depois de configurar um remote acessível.
- Publicar os dados num remote externo depende da confirmação de licença (seção 3.1).

### 7.4 Docker

O `Dockerfile` empacota **somente a API de inferência** com o checkpoint oficial v2. A imagem não treina modelos e não contém datasets, relatórios, avaliação cega, MLflow nem `.env`. Testado localmente com Docker 29.9.3 (Docker Desktop, Windows):
- build e execução, com o usuário `appuser`;
- `HEALTHCHECK` "healthy";
- `/` e `/health` (época 11);
- `/generate` nas 5 condições, mais condição inválida (400) e `num_names` 0 (422);
- `/docs` e a interface web gerando nomes.

Como a imagem foi montada:
- **Base:** `python:3.13-slim`, a mesma versão de Python do projeto, sem ferramentas de compilação.
- **Dependências:** `requirements-api.txt`, um subconjunto de `requirements.txt` com as mesmas versões fixadas.
  - O `torch==2.15.0` vem do índice CPU do PyTorch, sem bibliotecas CUDA.
  - Ficam de fora dvc, mlflow, matplotlib, pytest, pyarrow e httpx.
- **Conteúdo:** `.dockerignore` em modo lista de permissão. Entram apenas:
  - `src/api/`, `src/models/` e `src/data/tokenizer.py`;
  - `data/processed/tokenizer.json`;
  - `models/experiments_v2/transformer_lr_1e-3_v2.pt`.
- **Execução:** usuário sem privilégios (`appuser`), porta 8000 e `HEALTHCHECK` em `/health`.
- **Tamanho:** cerca de 1,6 GB em disco (cerca de 350 MB compactada), a maior parte do PyTorch.

Pré-requisito: Docker instalado e em execução (no Windows, o Docker Desktop).

Construir a imagem, na raiz do projeto:

```powershell
docker build -t ia-generativa-pit:1.0 .
```

Iniciar o contêiner:

```powershell
docker run -d --name ia-generativa-pit -p 8000:8000 ia-generativa-pit:1.0
```

Depois que o contêiner subir:
- interface web: http://localhost:8000/
- Swagger: http://localhost:8000/docs
- saúde: http://localhost:8000/health, que retorna `status: healthy`, `model_loaded: true` e `checkpoint_epoch: 11`.

Gerar nomes:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/generate -ContentType "application/json" -Body '{"condition": "biblico|feminino", "num_names": 5, "temperature": 0.8, "top_k": 8, "seed": 42}'
```

Ver os logs:

```powershell
docker logs ia-generativa-pit
```

Parar o contêiner:

```powershell
docker stop ia-generativa-pit
```

Remover o contêiner:

```powershell
docker rm ia-generativa-pit
```

Para reconstruir depois de mudar código ou checkpoint, pare e remova o contêiner, rode de novo o `docker build` e o `docker run` acima.

Limitações:
- o modelo vem embutido na imagem; trocar o checkpoint exige reconstruí-la;
- a imagem não roda testes, treino, avaliação nem MLflow;
- a porta 8000 do host precisa estar livre;
- a imagem não foi publicada em nenhum registry.

### 7.5 Monitoramento e operação

**Não implementado.** O projeto não tem Prometheus, Grafana, Evidently, rota `/metrics`, detecção de drift, Kubernetes nem CI/CD; foi feita uma busca no código, nas dependências e no Dockerfile.

O que existe hoje:
- o endpoint `/health`;
- o `HEALTHCHECK` do Docker;
- logs da API, com condição, quantidade de nomes e latência de cada geração.

Como plano, não como funcionalidade entregue:
- monitorar latência (p95), taxa de erros 4xx/5xx e distribuição das condições pedidas;
- expor métricas para Prometheus e Grafana se houvesse uso real;
- em caso de degradação, comparar com a versão anterior e retreinar ou reverter.

## 8. Instalação e execução

Requisitos: Python 3.13, apenas CPU. As versões estão fixadas em `requirements.txt`.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 8.1 API e interface web

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

| Rota | Função |
|---|---|
| `GET /` | Interface web: escolha da condição, quantidade, temperatura, top-k e seed |
| `GET /health` | Estado da API, época do checkpoint, dispositivo, vocabulário e condições |
| `POST /generate` | Geração condicional com os pesos treinados |
| `GET /docs`, `GET /redoc` | Documentação interativa (OpenAPI) |

Parâmetros de `POST /generate`:
- `condition`: obrigatório; aceita `biblico|masculino`, `biblico_masculino` ou `biblico masculino`;
- `num_names`: de 1 a 50, padrão 5;
- `temperature`: maior que 0 e até 2, padrão 0,8;
- `top_k`: de 1 a 36, padrão 8;
- `seed`: opcional.

Condição inválida retorna 400; parâmetro fora do limite retorna 422. A interface limita a quantidade a 20 e o top-k a 25.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/generate -ContentType "application/json" -Body '{"condition": "brasileiro|popular", "num_names": 5, "temperature": 0.8, "top_k": 8, "seed": 42}'
```

A API carrega na inicialização o checkpoint oficial (`DEFAULT_MODEL_PATH` em `src/models/inference.py`). A arquitetura é reconstruída a partir de `model_config` do checkpoint. Também há uma interface de linha de comando:

```powershell
.\.venv\Scripts\python.exe -m src.models.inference --condition "biblico|feminino" -n 5 --seed 42
```

### 8.2 Testes

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

São 116 testes, em 8 arquivos:
- tokenizer;
- Transformer (forward, máscara causal, backward);
- dataset (schema, splits, ausência de vazamento, critério de detecção dos dados DVC);
- checkpoint oficial (metadados, SHA-256 e se é o padrão da API), com compatibilidade também do checkpoint histórico;
- inferência;
- API (`/health`, `/generate`, erros 400 e 422, `/docs`, interface);
- avaliação automatizada e avaliação cega.

Nenhum teste reavalia o modelo no conjunto de teste.

**Testes que dependem dos dados DVC.** Quatro testes de `tests/test_dataset.py` leem `data/curated/` e `data/processed/names_processed.*`. Esses arquivos não estão no Git: são saídas do estágio DVC `prepare_data`.

A mensagem de skip lista os caminhos dos arquivos de dados ausentes e informa que eles são saídas do pipeline DVC (`dvc.yaml`/`dvc.lock`, a partir de `data/raw.dvc`). Ela indica duas alternativas de recuperação:
- `dvc pull`, depois de configurar um remote DVC acessível, já que o repositório não define um remote compartilhado;
- `dvc repro`, com os dados RAW presentes em `data/raw/`.

- **Se a saída DVC inteira estiver ausente** (por exemplo, num clone novo), o teste aparece como `SKIPPED`, com a mensagem "Dados DVC ausentes (…)".
- **Se a saída existir só em parte** (um arquivo faltando ou corrompido), o teste roda e falha normalmente.
- Os demais 112 testes não dependem desses dados: o `tokenizer.json` e os checkpoints estão no Git.

Para executar os testes de dados, recupere os dados antes de rodar o pytest:

```powershell
dvc pull
```

**Limitação atual:** o repositório não define nenhum remote compartilhado (`.dvc/config` está vazio). O único remote existente, `local_storage`, está configurado só na máquina original (seção 7.3). Por isso, num clone novo, o `dvc pull` só funciona depois de configurar um remote acessível. Até lá, as alternativas são:
- na máquina original: `dvc pull -r local_storage` ou `dvc checkout`, a partir do cache;
- em qualquer máquina: baixar as fontes brutas pelas URLs da seção 3.1, conferir o SHA-256, colocá-las em `data/raw/` e regenerar com `dvc repro`, ou com os dois scripts na ordem da seção 8.3. Confira o resultado com `dvc status`, com as contagens de `reports/metrics/dataset_summary.json` e com os testes.

### 8.3 Reprodução do pipeline

Na ordem, a partir da raiz do projeto:

1. `src/data/prepare_data.py`: gera `data/processed`, `data/curated` e `reports/metrics/dataset_summary.json`.
2. `src/data/tokenizer.py`: vocabulário construído só com o treino, salvo em `data/processed/tokenizer.json`.

   Os passos 1 e 2 são os estágios `prepare_data` e `build_tokenizer` do `dvc.yaml` e podem ser executados juntos com `dvc repro` (seção 7.2). Não é preciso executá-los quando `dvc status` já indica que tudo está em dia.
3. `src/training/train_bigram.py` e `src/training/train_transformer.py`: baselines históricos. **Atenção:** os dois avaliam o teste ao final e sobrescrevem os checkpoints e as métricas históricas.
4. `src/training/experiment_lr_v2.py` e `src/training/experiment_architecture_ablation.py`: experimentos só com treino e validação.
5. `src/training/create_experiment_report.py`: relatório consolidado.

`src/evaluation/final_test_evaluation.py --split validation` confere o procedimento na validação, sem gravar nada. Com `--split test`, ele aborta porque a avaliação final já existe.

Todos os experimentos usam seed 42 em CPU. Pequenas diferenças numéricas entre máquinas e versões de bibliotecas são possíveis.

## 9. Estrutura

```text
.
├── data/
│   ├── raw/              # Fontes originais (DVC, fora do Git)
│   ├── processed/        # Dataset unificado e tokenizer.json
│   ├── curated/          # Treino, validação e teste (DVC, fora do Git)
│   └── manifest.json     # Proveniência, licenças, hashes e preparação
├── models/               # Checkpoints: oficial em experiments_v2/, histórico transformer_best.pt
├── reports/
│   ├── figures/          # Curvas de treino e validação, comparações
│   ├── metrics/          # JSONs de treino, experimentos, avaliações; final_evaluation/ (teste final)
│   ├── experiment_comparison.md
│   ├── model_selection_decision.md
│   └── qualitative_analysis_v2.md
├── src/
│   ├── data/             # Preparação, tokenizer e dataset
│   ├── models/           # Bigrama, Transformer e inferência
│   ├── training/         # Treinos, experimentos e relatório
│   ├── evaluation/       # Avaliações qualitativa, automatizada, cega e teste final
│   ├── tracking/         # Importação para o MLflow
│   └── api/              # FastAPI e interface (static/index.html)
├── tests/                # pytest
├── anotacoes/            # Anotações semanais de estudo
├── dvc.yaml, dvc.lock    # Pipeline DVC de dados (prepare_data, build_tokenizer) e hashes
├── Dockerfile            # Imagem da API de inferência (com .dockerignore e requirements-api.txt)
├── requirements.txt      # Ambiente completo (versões fixadas)
├── minigpt.py            # Código-base da aula (professor)
├── cronograma.md
└── rubrica.md
```

## 10. Limitações

**Científicas**
- Todos os experimentos usaram uma única seed; não há estimativa de variância entre treinos.
- Nenhum modelo tem convergência comprovada em 12 épocas. O modelo maior, o original e o LR 1e-4 tiveram o melhor resultado na última época.
- O controle condicional é fraco: só 2/25 nomes na categoria pedida, e 10/25 cópias do treino.
- A avaliação automatizada é heurística, tem efeito teto e não substitui avaliação humana. A avaliação humana cega não foi realizada.
- A divisão foi agrupada por nome normalizado, mas **não é estratificada**. A condição bíblico|feminino tem só 150 nomes (119 no treino, 15 na validação e 16 no teste), então as métricas dessa condição são ruidosas.
- A loss mede a previsão de caracteres de nomes reais, não a qualidade nem a originalidade dos nomes gerados.
- Os nomes bíblicos estão na grafia inglesa da fonte, e só o primeiro nome foi mantido.
- As categorias brasileiras dependem de limites de frequência definidos neste projeto.
- A avaliação final no teste foi executada **uma única vez** para o modelo oficial. Ela não deve ser repetida, nem usada para ajustar ou escolher modelos.

**Técnicas**
- Os runs do MLflow foram importados depois do treino e ficam só na máquina local.
- O DVC tem pipeline (`dvc.yaml`/`dvc.lock`) e um backup local no mesmo disco (C:), mas nenhum remote compartilhado. Um clone novo não recupera os dados com `dvc pull` sem configurar um remote.
- A reprodução byte a byte dos dados foi comprovada só no ambiente da seção 7.2.
- A licença da compilação do IBGE não foi verificada de forma independente. Por isso, os dados não são publicados.
- Ao registrar o pipeline, o DVC também guardou no cache local cópias das duas saídas `cache: false` (`tokenizer.json` e `dataset_summary.json`) e um registro de execução ("run-cache"). É aditivo e não afeta os dados nem o backup.
- O Docker cobre só a API de inferência. Treino, avaliação e MLflow rodam no ambiente virtual local.
- O caminho do checkpoint está fixo no código; não há variável de ambiente.
- O `/health` informa a época, mas não o arquivo do checkpoint.
- A `seed` da API altera o gerador aleatório global do PyTorch.

## 11. Uso responsável

Os nomes gerados são sugestões sintéticas. Não representam identidade, origem religiosa, histórica ou étnica comprovada, nem a frequência real de uso. Os dados vêm de fontes públicas com proveniência registrada (seção 3.1). Os dados brutos e derivados não são redistribuídos por este repositório. O projeto não coleta dados de usuários.

## 12. Créditos

- `minigpt.py` é o código-base fornecido em aula pelo professor da disciplina e serviu de ponto de partida para entender o MiniGPT.
- Pipeline de dados, tokenizer, modelos, treinos, experimentos, avaliações, API, interface e testes deste repositório foram desenvolvidos neste projeto.
- Dados:
  - Theographic Bible Metadata, de Robert Rouse e colaboradores, licença CC BY-SA 4.0;
  - IBGE, Nomes no Brasil, Censo 2022, pela compilação `olob0/ibge-nomes-no-brasil-2022` de Gabriel Lobo. A licença da compilação está registrada no manifesto como CC BY 4.0, ainda sem verificação independente (seção 3.1).

Planejamento e critérios: [`cronograma.md`](cronograma.md) e [`rubrica.md`](rubrica.md).

## 13. Entrega

O guia de estudo da defesa individual diz que a entrega é um ZIP do projeto ou um link GitHub público, com `ENTREGA_IA.json` na raiz, README, dependências, código, dados ou acesso autorizado/versionado, treinamento, métricas, experimentos, checkpoint, testes e evidências de execução, sem `.venv`, chaves ou dados pessoais. Esse guia não é o edital oficial.

Situação:
- **Link GitHub:** https://github.com/joaoclaudiotech/projeto-ia-generativa-pit é acessível sem login, ou seja, público. O repositório não contém `.venv`, `.env`, credenciais, `mlflow.db`, `mlruns/`, os dados RAW e derivados (só no DVC), a chave da avaliação cega nem o arquivo de amostras por modelo.
- **`ENTREGA_IA.json`: pendente.** O arquivo não existe, e nem o projeto nem o guia definem o formato esperado pelo painel. Ele não será criado com um formato inventado: **é preciso obter o schema com o professor ou responsável pelo painel.**
- **Dados:** o "acesso autorizado/versionado" é atendido pelos ponteiros DVC, pelo `dvc.lock` e pelas URLs e SHA-256 da seção 3.1. Os dados não são publicados enquanto a licença da compilação do IBGE não for confirmada.
- **ZIP (alternativa):** um ZIP deve ser gerado a partir dos arquivos versionados (por exemplo, `git archive`), não da pasta de trabalho, para não incluir `.venv`, `mlflow.db`, `mlruns/`, `.dvc/cache`, `.dvc/config.local`, `data/` ou os arquivos ignorados da avaliação cega.

## 14. Preparação para a defesa individual

Referência: guia de estudo "Defenda a sua IA", material complementar que não é o edital oficial. O guia sugere **10 a 12 minutos** mais perguntas, e **o tempo deve ser confirmado com o professor.** Use só os números reais abaixo; todos estão nos arquivos citados.

### 14.1 Roteiro

| Tempo | Bloco | O que dizer, com os dados deste projeto |
|---|---|---|
| ~1 min | Problema | Gerar nomes próprios condicionados a 5 categorias (bíblico masculino e feminino; brasileiro popular, intermediário e menos comum). Entrada: a categoria; saída: nomes gerados caractere por caractere. Métrica: macro loss (entropia cruzada média por categoria). |
| ~3 min | Big Data | 2 fontes (Theographic em JSON, IBGE em Parquet) com ingestão em lote. 5 Vs (seção 3.4). RAW → PROCESSED → CURATED. 130.254 registros e 129.837 nomes únicos. Divisão por hash do nome (seed 42): 104.044 / 13.108 / 13.102, sem sobreposição, **não estratificada**; bíblico feminino com 150 nomes. |
| ~3 min | IA | Baseline bigrama; Transformer causal com 28.836 parâmetros; loss; forward, `loss.backward()` e `optimizer.step()`; curvas; 3 runs de learning rate comparáveis; seleção pela validação (2,052469); teste executado uma única vez (macro 2,050700) contra o bigrama (2,405078). |
| ~3 min | MLOps | Git (histórico); DVC (`data/raw.dvc`, `dvc.yaml` com 2 estágios de dados, `dvc.lock`, backup local); MLflow (6 runs, das quais 3 controladas); 116 testes; API FastAPI; Docker validado. Monitoramento ainda não implementado. |
| ~1–2 min | Demonstração e conclusão | Gerar nomes ao vivo; mostrar uma limitação real (controle condicional fraco, cópias do treino) e os próximos passos. |

### 14.2 Evidências para ter abertas

- **Fonte e manifesto:** `data/manifest.json` e README, seção 3.1.
- **Preparação e divisão:** `src/data/prepare_data.py` (função `assign_split`) e `reports/metrics/dataset_summary.json`.
- **Arquitetura:** `src/models/transformer.py`; baseline em `src/models/bigram.py`.
- **Treino:** `src/training/experiment_lr_v2.py` (laço com forward, loss, backward e `optimizer.step()`; a loss é calculada por `calculate_sample_losses`, em `src/training/train_transformer.py`).
- **Curvas:** `reports/figures/lr_v2_training_balanced_loss.png`, `reports/figures/lr_v2_validation_macro_loss.png`, `reports/figures/lr_v2_best_validation_comparison.png` e `reports/figures/all_experiments_validation_comparison.png`.
- **Experimentos:** `reports/experiment_comparison.md`.
- **Checkpoint e seleção:** `models/experiments_v2/transformer_lr_1e-3_v2.pt` e `reports/model_selection_decision.md`.
- **Avaliação final já registrada:** `reports/metrics/final_evaluation/final_test_evaluation.md`.
- **Avaliação qualitativa:** `reports/qualitative_analysis_v2.md`.
- **MLflow:** interface local (seção 7.1).
- **DVC:** `dvc.yaml`, `dvc.lock` e `data/raw.dvc`.
- **Testes:** `tests/`.
- **API e Docker:** `src/api/main.py` e `Dockerfile`.

### 14.3 Comandos seguros para a demonstração

Esses comandos não alteram dados nem consomem o teste:

```powershell
git log --oneline -10
```

```powershell
.\.venv\Scripts\dvc.exe dag
```

```powershell
.\.venv\Scripts\dvc.exe status
```

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```powershell
docker ps
```

Com o contêiner (seção 7.4) ou a API local (seção 8.1) no ar, abra http://localhost:8000/, http://localhost:8000/docs e http://localhost:8000/health. Gere nomes com uma condição válida e mostre o erro 400 de uma condição inválida.

**Não executar na demonstração:**
- `dvc repro`, que regenera os dados;
- `src/training/train_*.py`, que retreinam e reavaliam o teste, sobrescrevendo checkpoints e métricas históricas;
- `src/evaluation/final_test_evaluation.py --split test`, porque o teste já foi usado.

### 14.4 Perguntas prováveis e respostas baseadas em evidências (rascunho do aluno)

**Por que um Transformer?**
- A tarefa é gerar sequências: o próximo caractere depende dos anteriores e da categoria.
- A atenção causal permite usar todo o prefixo do nome, e não só o último caractere, como faz o bigrama.
- Evidência: macro loss de validação 2,052 contra 2,427 do bigrama.

**Diferença entre o baseline e o modelo oficial**
- O bigrama condicional (6.480 parâmetros) só olha o caractere anterior e a categoria.
- O Transformer (28.836 parâmetros) olha todo o contexto até 32 tokens.
- Validação: 2,426722 contra 2,052469. Teste, avaliado uma vez: macro 2,405078 contra 2,050700 e token 2,371120 contra 1,990445. O Transformer foi melhor nas 5 categorias.

**Loss e perplexidade**
- A loss é a entropia cruzada do próximo caractere, sem o PAD.
- A perplexidade é exp(loss). Valores **derivados** dos números registrados, não calculados por um script do projeto:
  - teste, token: exp(1,990445) ≈ 7,32 para o Transformer, contra exp(2,371120) ≈ 10,71 para o bigrama;
  - teste, macro: exp(2,050700) ≈ 7,77 contra exp(2,405078) ≈ 11,08.
- Interpretação: o modelo hesita, em média, entre cerca de 7 caracteres plausíveis por passo.

**Atenção causal**
- Q, K e V são projeções da mesma sequência; softmax(QKᵀ/√d)·V.
- A máscara impede que uma posição veja posições futuras (`src/models/transformer.py`).
- Há 4 cabeças e 2 camadas.

**Por que dividir os dados por nome, e não por registro?**
- 413 nomes aparecem em mais de uma categoria. Dividir por registro poderia colocar o mesmo nome no treino e no teste, o que seria vazamento.
- O hash SHA-256 de "42:nome" garante que cada nome fica num conjunto só (0 sobreposições).
- Limitação: a divisão não é estratificada, embora a rubrica peça estratificação. Isso precisa ser confirmado com o professor.

**Classe minoritária**
- Bíblico feminino tem 150 nomes: 119 no treino, 15 na validação e 16 no teste.
- O treino usa pesos inversos à frequência e a macro loss dá o mesmo peso às 5 categorias.
- Mesmo assim, as métricas dessa categoria são ruidosas: no teste, 2,0252 com n = 16.

**Como o checkpoint oficial foi escolhido**
- Pela validação, com a decisão registrada **antes** do teste (`reports/model_selection_decision.md`).
- O modelo maior teve validação menor (2,016554), mas o melhor resultado dele foi na última época, com uma seed só e sem ganho na avaliação heurística (4,77 contra 4,79).
- O v2 com learning rate 1e-3 tem protocolo controlado e um terço dos parâmetros.

**Diferença entre Git e DVC**
- O Git versiona código, documentos, checkpoints pequenos, `dvc.yaml`, `dvc.lock` e `data/raw.dvc`.
- O DVC guarda o conteúdo dos dados por hash no cache e no remote. Os dados não vão para o Git.
- O `dvc.lock` liga cada versão do código aos hashes exatos dos dados.

**MLflow e runs comparáveis**
- As 3 runs comparáveis são as do experimento "MiniGPT - Learning Rates Controlados v2": `lr_1e-2_v2`, `lr_1e-3_v2` e `lr_1e-4_v2`.
- Só o learning rate variou. Os pesos iniciais e a ordem dos batches foram os mesmos (tags `same_initial_weights` e `same_train_batch_order`), e o teste não foi usado.
- Métricas por época: `train_balanced_loss`, `validation_macro_loss`, `validation_token_loss`, losses por categoria, `best_epoch` e `best_validation_macro_loss`.
- A run `lr_1e-3_v2` (melhor validação, 2,052469) corresponde ao checkpoint oficial.
- As 3 runs v1 são preliminares, com outro protocolo, e não devem ser comparadas com as v2.
- Todas as runs foram importadas depois do treino.

**Como funciona a API**
- O FastAPI carrega o checkpoint oficial uma vez na inicialização.
- O `POST /generate` valida a entrada com Pydantic (400 para condição inválida, 422 para parâmetros fora do limite).
- A geração é autorregressiva com temperatura e top-k, a partir de `<bos>` mais o token de condição. A resposta vem dos pesos, não de valores fixos.

**Reprodutibilidade**
- Versões fixadas em `requirements.txt`; seeds fixas; `dvc.lock`.
- A regeneração dos dados numa cópia isolada produziu os 10 artefatos byte a byte iguais (Python 3.13.17, pandas 3.1.1, pyarrow 26.0.1).
- O backup DVC local foi validado por recuperação isolada.
- O Docker reproduz a API.
- Limitação: sem remote compartilhado, um clone novo precisa regenerar os dados a partir das fontes.

**Limitações e próximos passos**
- Uma única seed; convergência não comprovada; controle condicional fraco (2/25 nomes na categoria pedida, 10/25 cópias do treino); divisão não estratificada; avaliação humana não realizada; monitoramento não implementado; licença do IBGE a confirmar.
- Próximos passos: várias seeds, mais épocas com parada antecipada, métrica de aderência à categoria, avaliação humana cega e remote DVC compartilhado após confirmar a licença.
