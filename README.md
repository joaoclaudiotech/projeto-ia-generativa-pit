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

| Item | Modelo oficial |
|---|---|
| Tipo | Transformer causal decoder-only por caractere, condicionado por token de categoria |
| `d_model` / heads / camadas | 32 / 4 / 2 |
| Contexto / dropout | 32 tokens / 0,1 |
| Vocabulário | 36 tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`, 5 tokens de condição, `-` e `a`–`z` |
| Parâmetros | 28.836 |

A atenção usa máscara causal. Cada bloco tem atenção multi-cabeça, feed-forward, conexões residuais e LayerNorm (`src/models/transformer.py`). A loss é a entropia cruzada do próximo caractere. O PAD é ignorado, e a previsão do token de condição não entra na loss. No treino, a loss de cada nome é ponderada pelo inverso da frequência da sua condição, para equilibrar as categorias. A métrica de seleção é a **macro loss**: a média simples das losses das 5 condições.

## 3. Dados

### 3.1 Fontes e licenças

Detalhes, hashes SHA-256 e atribuições estão em [`data/manifest.json`](data/manifest.json).

| Fonte | Arquivo bruto | Licença |
|---|---|---|
| Theographic Bible Metadata (Robert Rouse e colaboradores), via Free Use Bible API | `data/raw/theographic_people.json` (3.067 registros) | CC BY-SA 4.0 |
| IBGE — Nomes no Brasil, Censo 2022, compilação de Gabriel Lobo (Hugging Face `olob0/ibge-nomes-no-brasil-2022`) | `data/raw/ibge_name_ranking.parquet` (330.059 registros) | CC BY 4.0 (compilação). Segundo a página da compilação, os dados originais do IBGE são de domínio público. |

Como a fonte Theographic é CC BY-SA 4.0, derivados redistribuídos desses dados devem manter atribuição e a mesma licença.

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
| **Valor** | Os dados fornecem pares (condição, nome) suficientes para treinar e validar um gerador de nomes condicionado por categoria e comparar o modelo com um baseline, com proveniência rastreável e licença compatível com uso acadêmico. A condição bíblico feminino tem poucos exemplos, o que limita o valor dos dados para essa categoria. |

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

### 7.2 DVC

O DVC está inicializado (`.dvc/`). Os dados são versionados por `data/raw.dvc`, `data/curated.dvc` e `data/processed/names_processed.{csv,parquet}.dvc`; os arquivos de dados em si são ignorados pelo Git.

Limitações atuais:
- **não há remote configurado**, então `dvc pull` não funciona em outra máquina;
- **não há `dvc.yaml`/`dvc.lock`**, ou seja, não há pipeline `dvc repro`;
- os checkpoints `.pt` são versionados diretamente no Git.

Para reproduzir os dados, baixe os dois arquivos brutos pelas URLs de `data/manifest.json`, confira o SHA-256 e coloque-os em `data/raw/`.

### 7.3 Docker

O `Dockerfile` empacota **somente a API de inferência** com o checkpoint oficial v2. A imagem não treina modelos e não contém datasets, relatórios, avaliação cega, MLflow nem `.env`. Testado com Docker 29.9.3 (Docker Desktop, Windows): build, execução, `/`, `/health`, `/generate` nas 5 condições, `/docs` e a interface web.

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

**Testes que dependem dos dados DVC.** Quatro testes de `tests/test_dataset.py` leem `data/curated/` e `data/processed/names_processed.*`. Esses arquivos não estão no Git, e sim no DVC (`data/curated.dvc` e `data/processed/names_processed.{csv,parquet}.dvc`).

- **Se a saída DVC inteira estiver ausente** (por exemplo, num clone novo), o teste aparece como `SKIPPED`, com a mensagem "Dados DVC ausentes (…)".
- **Se a saída existir só em parte** (um arquivo faltando ou corrompido), o teste roda e falha normalmente.
- Os demais 112 testes não dependem desses dados: o `tokenizer.json` e os checkpoints estão no Git.

Para executar os testes de dados, recupere os dados antes de rodar o pytest:

```powershell
dvc pull
```

**Limitação atual:** o DVC ainda não tem remote configurado (`.dvc/config` está vazio). Por isso, num clone novo, o `dvc pull` só vai funcionar depois que um remote for configurado. Até lá, as alternativas são:
- na máquina original, onde o cache DVC existe: `dvc checkout`;
- em qualquer máquina: baixar as fontes brutas pelas URLs de `data/manifest.json`, conferir o SHA-256, colocá-las em `data/raw/` e regenerar com `src/data/prepare_data.py`. O processo é determinístico e deve produzir as mesmas camadas e a mesma divisão. Confira as contagens com `reports/metrics/dataset_summary.json`.

### 8.3 Reprodução do pipeline

Na ordem, a partir da raiz do projeto:

1. `src/data/prepare_data.py`: gera `data/processed`, `data/curated` e `reports/metrics/dataset_summary.json`.
2. `src/data/tokenizer.py`: vocabulário construído só com o treino, salvo em `data/processed/tokenizer.json`.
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
│   ├── metrics/          # JSONs de treino, experimentos, avaliações e teste final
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
├── Dockerfile            # Imagem da API de inferência (com .dockerignore e requirements-api.txt)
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
- A divisão não é estratificada. A condição bíblico|feminino tem 119/15/16 exemplos, então as métricas dessa condição são ruidosas.
- A loss mede a previsão de caracteres de nomes reais, não a qualidade nem a originalidade dos nomes gerados.
- Os nomes bíblicos estão na grafia inglesa da fonte, e só o primeiro nome foi mantido.
- As categorias brasileiras dependem de limites de frequência definidos neste projeto.
- O conjunto de teste já foi usado para o modelo oficial e não deve orientar novos ajustes.

**Técnicas**
- Os runs do MLflow foram importados depois do treino e ficam só na máquina local.
- O DVC não tem remote nem `dvc.yaml`/`dvc.lock`.
- O Docker cobre só a API de inferência. Treino, avaliação e MLflow rodam no ambiente virtual local.
- O caminho do checkpoint está fixo no código; não há variável de ambiente.
- O `/health` informa a época, mas não o arquivo do checkpoint.
- A `seed` da API altera o gerador aleatório global do PyTorch.

## 11. Uso responsável

Os nomes gerados são sugestões sintéticas. Não representam identidade, origem religiosa, histórica ou étnica comprovada, nem a frequência real de uso. Os dados vêm de fontes públicas e licenciadas (seção 3.1). O projeto não coleta dados de usuários.

## 12. Créditos

- `minigpt.py` é o código-base fornecido em aula pelo professor da disciplina e serviu de ponto de partida para entender o MiniGPT.
- Pipeline de dados, tokenizer, modelos, treinos, experimentos, avaliações, API, interface e testes deste repositório foram desenvolvidos neste projeto.
- Dados: Theographic Bible Metadata (CC BY-SA 4.0) e IBGE Censo 2022 via compilação `olob0/ibge-nomes-no-brasil-2022` (CC BY 4.0).

Planejamento e critérios: [`cronograma.md`](cronograma.md) e [`rubrica.md`](rubrica.md).
