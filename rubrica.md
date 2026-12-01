# Rubrica de Avaliação Oficial

Critérios oficiais de avaliação do projeto integrador (nota máxima: 10,0 pontos, sendo 7,0 do projeto prático e 3,0 da apresentação e defesa oral).
Esta rubrica substitui qualquer versão preliminar anterior.

> **Nota sobre este documento (atualizada em 01/12/2026).**
> - A coluna "Status" e a coluna "Evidência verificada" são uma **autoavaliação do aluno**, feita a partir de arquivos e verificações do repositório. **Não representam avaliação nem aprovação do professor.**
> - Nenhum documento original da instituição com esta rubrica está no projeto. Por isso, **a fidelidade destes critérios e pesos ao enunciado oficial não foi confirmada.**
> - Os critérios, as evidências esperadas e os pesos abaixo foram preservados como estavam.
> - Os status usados são: Atendido; Parcialmente atendido; Pendente; Não verificável.

---

## Critérios Eliminatórios ("Não atende IA do zero")
As seguintes práticas desqualificam o projeto quanto à exigência de construção própria:
- Interface chamando API comercial de terceiros.
- Utilização de modelo pré-treinado como núcleo do projeto.
- Métricas de desempenho inventadas ou não calculadas a partir de dados reais.
- Treinar o modelo utilizando dados da partição de teste (vazamento de dados).
- API que devolve respostas estáticas ou fixas em vez de executar inferência real com os pesos treinados.

*Autoavaliação:* nenhuma dessas práticas foi identificada.
- A interface chama só a API local.
- O modelo foi treinado do zero.
- As métricas foram calculadas pelos scripts a partir dos dados.
- O treino e a seleção usaram só treino e validação.
- A API executa inferência com os pesos do checkpoint oficial, coberta por `tests/test_api.py`.

---

## Tabela de Avaliação

| Bloco | Item | Pontos máx. | Evidência no repositório (arquivo/pasta esperada) | Status (autoavaliação) | Evidência verificada |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Big Data + Eng. de Dados** | Origem / 5 Vs | 0,40 | `data/manifest.json`, `README.md` | Atendido | O manifesto tem fontes, URLs, contagens, SHA-256 (conferidos com `data/raw/`) e licenças. Os 5 Vs e o processamento em lote estão no README, seção 3.4. Ressalva: a licença da compilação do IBGE não foi verificada de forma independente (README, seção 3.1). |
| **Big Data + Eng. de Dados** | Pipeline e camadas | 0,60 | `data/raw/`, `data/processed/`, `data/curated/`, `src/data/` | Atendido | As 3 camadas existem e são geradas por `src/data/prepare_data.py`, que é o estágio `prepare_data` do `dvc.yaml`. A regeneração numa cópia isolada produziu os mesmos bytes. |
| **Big Data + Eng. de Dados** | Qualidade / splits / leakage | 0,55 | `src/data/`, relatórios/scripts de split estratificado sem vazamento | Parcialmente atendido | Há deduplicação e 0 nomes em comum entre treino, validação e teste (script, `tests/test_dataset.py` e recontagem). **A divisão é agrupada por nome (hash SHA-256, seed 42) e NÃO é estratificada.** Bíblico\|feminino tem 119/15/16 exemplos. Limitação documentada no README (seção 3.3); a aceitação deve ser confirmada com o professor. |
| **Big Data + Eng. de Dados** | Formatos e processamento | 0,35 | `src/data/`, `data/processed/`, scripts de padronização | Atendido | Entradas em JSON e Parquet, saídas em CSV e Parquet. Normalização NFC e casefold, esquema unificado e `reports/metrics/dataset_summary.json`. |
| **IA própria** | Baseline | 0,45 | `src/models/`, `reports/metrics/` (baseline de bigramas) | Atendido | `src/models/bigram.py` e `reports/metrics/bigram_training.json`: macro loss de validação 2,426722; macro loss de teste 2,405078 (histórica). |
| **IA própria** | Arquitetura e treino dos pesos | 0,90 | `src/models/`, `src/training/` (Transformer e treinamento próprio) | Atendido | Transformer causal próprio (`src/models/transformer.py`), treinado do zero (`src/training/`), sem modelo pré-treinado. Modelo oficial com 28.836 parâmetros. |
| **IA própria** | Treino / validação | 0,70 | `src/training/`, `reports/figures/` (curvas de loss de treino e validação) | Atendido | Curvas em `reports/figures/lr_v2_*.png` e histórico por época nos JSONs. Ressalva: convergência não comprovada e uma única seed. |
| **IA própria** | Comparação de experimentos e teste final | 0,65 | `reports/metrics/` (3 experimentos comparados e teste final avaliado uma única vez) | Atendido | Três experimentos comparados pela validação: learning rate v2, modelo maior e ablação sem condição (`reports/experiment_comparison.md`). Escolha registrada antes do teste (`reports/model_selection_decision.md`). Teste avaliado uma vez (`reports/metrics/final_evaluation/`): macro 2,050700, token 1,990445. |
| **IA própria** | Checkpoint / inferência | 0,40 | `models/best.pt` com metadados de configuração, scripts de geração (temperatura e top-k) | Atendido | O checkpoint oficial é `models/experiments_v2/transformer_lr_1e-3_v2.pt` (o nome difere de `best.pt`), com metadados de arquitetura, época, LR e seed. A geração com temperatura e top-k está em `src/models/inference.py`. |
| **MLOps + produto** | Git / README / ambiente | 0,40 | Repositório Git estruturado, `README.md`, `requirements.txt` | Atendido | Repositório público com histórico de commits, README atualizado, `requirements.txt` com versões fixadas e `pip check` sem conflitos. |
| **MLOps + produto** | MLflow | 0,40 | MLflow com registro de pelo menos 3 runs (parâmetros, métricas e artefatos) | Parcialmente atendido | Seis runs no `mlflow.db` local, com parâmetros, métricas por época e artefatos. Ressalvas: foram importadas depois do treino; o banco é local e não está no Git; o modelo maior, a ablação e o bigrama não foram registrados. |
| **MLOps + produto** | DVC | 0,30 | `dvc.yaml`, pasta `.dvc/`, `dvc.lock` | Parcialmente atendido | `.dvc/`, `dvc.yaml` (estágios `prepare_data` e `build_tokenizer`) e `dvc.lock` existem, e `dvc status` está em dia. Há backup local `local_storage` validado. Ressalvas: `dvc.yaml` e `dvc.lock` foram criados localmente e aguardam commit; não há remote compartilhado. |
| **MLOps + produto** | API / interface | 0,35 | `src/api/` (FastAPI com endpoints `/health`, `/generate`, `/docs`) | Atendido | `src/api/main.py` tem `/`, `/health`, `/generate`, `/docs` e `/redoc`, e a interface fica em `src/api/static/index.html`. A inferência é real com o checkpoint oficial. |
| **MLOps + produto** | Testes / saúde | 0,30 | `tests/` (testes automatizados com pytest validando `/health` e geração) | Atendido | 116 testes com pytest (todos passam localmente), incluindo `/health` e `/generate`. Num clone sem dados, 4 testes de dados são marcados como skip. |
| **MLOps + produto** | Docker | 0,25 | `Dockerfile` funcional e instruções de execução do container | Atendido | `Dockerfile` construído e executado localmente; `/health`, `/generate`, `/docs` e a interface foram validados. As instruções estão no README, seção 7.4. A imagem não foi publicada em registry. |
| **Apresentação e defesa** | Problema | 0,35 | Slides da apresentação (Tela 1), contextualização no `README.md` | Pendente | Contextualização no README (seção 1); os slides não estão no repositório. |
| **Apresentação e defesa** | Dados | 0,65 | Slides da apresentação (Telas 2, 3 e 4), defesa técnica dos 5 Vs e pipeline | Pendente | O conteúdo técnico existe (README, seções 3 e 7.2); os slides ainda não foram feitos. |
| **Apresentação e defesa** | IA / treino | 0,70 | Slides da apresentação (Telas 5, 6 e 7), explicação de atenção, forward/backward e curvas | Pendente | Há curvas e relatórios em `reports/`; os slides ainda não foram feitos. |
| **Apresentação e defesa** | MLOps | 0,60 | Slides da apresentação (Tela 8), evidências de reprodutibilidade e rastreabilidade | Pendente | As evidências existem (Git, DVC, MLflow local, Docker); os slides ainda não foram feitos. |
| **Apresentação e defesa** | Demonstração | 0,45 | Demonstração prática ao vivo (Tela 9) consumindo a API com `best.pt` real | Pendente | A API e a interface funcionam (localmente e no Docker) com o checkpoint oficial; falta o ensaio da demonstração. |
| **Apresentação e defesa** | Respostas individuais | 0,25 | Segurança e domínio técnico nas respostas às 16 perguntas da banca | Pendente | As 16 respostas abaixo ainda estão em branco. Há um rascunho de respostas baseadas em evidências no README, seção 14.4; falta o ensaio. |

---

## Referência complementar: guia de estudo da defesa individual

Fonte: "Defenda a sua IA — Guia de Estudo" (`Guia_de_Estudo_Defesa_Individual_IA_Big_Data_MLOps_Redes_Neurais.md`, cópia local do aluno, fora do repositório). É **material de estudo, não edital**: o próprio guia diz que suas sugestões "não criam uma nova rubrica".

**Distribuição de pontos apresentada no guia** (não confirmada em edital ou documento oficial original):

| Critério (guia) | Pontos |
|---|---:|
| Big Data e Engenharia de Dados | 1,90 |
| Desenvolvimento e treinamento da IA | 3,10 |
| MLOps e engenharia do produto | 2,00 |
| **Subtotal: projeto de IA** | **7,00** |
| Apresentação e defesa individual | 3,00 |
| **Total** | **10,00** |

Esses blocos coincidem com a soma dos pesos por item da tabela acima: 0,40 + 0,60 + 0,55 + 0,35 = 1,90; 0,45 + 0,90 + 0,70 + 0,65 + 0,40 = 3,10; 0,40 + 0,40 + 0,30 + 0,35 + 0,30 + 0,25 = 2,00; apresentação = 3,00.

O guia sugere uma defesa de **10 a 12 minutos** em 5 partes: problema; Big Data; IA; MLOps; demonstração e conclusão. **O tempo deve ser confirmado com o professor.** O roteiro adaptado está no README, seção 14.

### Matriz de evidências

Legenda das colunas:
- **Guia?**: a orientação aparece explicitamente no guia (Sim) ou não.
- **Evidência técnica**: arquivo ou verificação do projeto.
- **Status**: autoavaliação do aluno. Não existe aprovação oficial do professor registrada.

Os itens que o guia trata como "estudar e saber explicar" (Spark, Kafka, Kubernetes, Prometheus e outros) não viram requisito de implementação.

**A. Big Data e Engenharia de Dados (1,90 no guia)**

| Orientação | Guia? | Evidência técnica | Status | Lacuna | Ação |
|---|---|---|---|---|---|
| Fonte e proveniência (versão, permissão, formato) | Sim | `data/manifest.json` (URLs, SHA-256 conferidos, contagens); README, seção 3.1 | Parcialmente atendido | A licença da compilação do IBGE não foi verificada de forma independente | Confirmar a licença com a fonte ou com o professor |
| Volume e formatos | Sim | 3.067 registros JSON e 330.059 Parquet brutos (2,2 MB), que resultam em 130.254 registros e 129.837 nomes únicos (Theographic 1.796, IBGE 128.458) | Atendido | — | — |
| Ingestão em lote | Sim | Leitura de arquivos em `data/raw/` por `prepare_data.py`; README, seção 3.4 | Atendido | Não há script de download (os brutos foram obtidos manualmente; as URLs estão no manifesto) | Explicar na defesa |
| Cinco Vs | Sim | README, seção 3.4 | Atendido | — | — |
| Camadas RAW, PROCESSED e CURATED | Sim | `data/raw/`, `data/processed/`, `data/curated/`; estágio `prepare_data` | Atendido | Camadas lógicas (pastas), não serviços | Explicar na defesa |
| Qualidade e normalização | Sim | NFC, casefold, filtros; validações no script; `dataset_summary.json` | Parcialmente atendido | Não há relatório de qualidade dedicado com contagens antes e depois de cada regra | Mostrar as contagens do README, seção 3.2 |
| Duplicatas | Sim | 1.232 duplicatas bíblicas removidas; 0 duplicatas (nome, perfil) | Atendido | — | — |
| Divisão treino, validação e teste | Sim | Hash SHA-256 com seed 42: 104.044 / 13.108 / 13.102; README, seção 3.3 | Parcialmente atendido | **Não estratificada** (a tabela acima pede estratificação); bíblico feminino com 150 nomes (119/15/16) | Confirmar com o professor se a divisão por grupo é aceita |
| Prevenção de vazamento | Sim | Divisão agrupada por nome normalizado; 0 sobreposições; tokenizer ajustado só no treino | Atendido | — | — |
| Versionamento e hashes | Sim | Manifesto (SHA-256); `data/raw.dvc`; `dvc.lock`; hash do teste registrado na avaliação final | Atendido | — | — |
| Arquitetura e escalabilidade | Sim (explicar) | Pandas e lote justificados pelo volume (README, seção 3.4) | Atendido | Spark e Kafka não implementados nem necessários | Saber explicar quando seriam usados |

**B. Desenvolvimento e treinamento da IA (3,10 no guia)**

| Orientação | Guia? | Evidência técnica | Status | Lacuna | Ação |
|---|---|---|---|---|---|
| Baseline | Sim | `src/models/bigram.py`: validação 2,426722; teste 2,405078 | Atendido | — | — |
| Arquitetura e treino do zero | Sim | `src/models/transformer.py` (causal, 32/4/2, 28.836 parâmetros), pesos iniciais aleatórios | Atendido | — | — |
| Tokenizer e embeddings | Sim | `src/data/tokenizer.py` (36 tokens, ajustado só no treino); embeddings de token e posição | Atendido | — | — |
| Atenção causal | Sim (se aplicável) | Máscara causal e 4 cabeças em `src/models/transformer.py` | Atendido | — | Saber explicar Q, K e V |
| Loss, forward, backward e otimizador | Sim | Entropia cruzada sem PAD, ponderada por condição; `loss.backward()` e AdamW `optimizer.step()` em `src/training/experiment_lr_v2.py` | Atendido | — | Abrir o laço de treino na defesa |
| Épocas, seed e checkpoint | Sim | Até 12 épocas, patience 4, seed 42; checkpoint com metadados | Atendido | Uma única seed | Declarar como limitação |
| Curvas de treino e validação | Sim | `reports/figures/lr_v2_training_balanced_loss.png`, `reports/figures/lr_v2_validation_macro_loss.png` | Atendido | Convergência não comprovada | Declarar como limitação |
| Comparação de experimentos | Sim | LR v2 (3 runs controladas), modelo maior e ablação; `reports/experiment_comparison.md` | Atendido | — | — |
| Seleção e teste reservado | Sim | Seleção pela validação (2,052469), registrada antes do teste; teste executado uma vez: macro 2,050700, token 1,990445 | Atendido | O teste não pode ser reutilizado para ajustes | — |
| Métricas e casos de erro | Sim | Loss e perplexidade derivada; análise qualitativa: 2/25 nomes na categoria pedida, 10/25 cópias | Parcialmente atendido | Controle condicional e qualidade semântica limitados; avaliação só heurística (não humana) | Mostrar um erro real na defesa |

**C. MLOps e engenharia do produto (2,00 no guia)**

| Orientação | Guia? | Evidência técnica | Status | Lacuna | Ação |
|---|---|---|---|---|---|
| Git e governança dos commits | Sim | 14 commits descritivos; repositório público acessível sem login; sem segredos | Atendido | Mudanças de DVC e documentação aguardam commit | Fazer o commit quando autorizado |
| DVC (versão dos dados e pipeline) | Sim | `data/raw.dvc`; `dvc.yaml` (`prepare_data`, `build_tokenizer`); `dvc.lock`; `dvc status` em dia; backup `local_storage` validado | Parcialmente atendido | Ainda não commitado; sem remote compartilhado; o pipeline não inclui treino | Commit; remote compartilhado só depois da licença |
| MLflow (3 runs comparáveis) | Sim | `lr_1e-2_v2`, `lr_1e-3_v2` e `lr_1e-4_v2` (só o LR varia; mesmo peso inicial e ordem de batches); parâmetros, métricas por época e artefatos; `lr_1e-3_v2` é o checkpoint oficial | Parcialmente atendido | Runs importadas depois do treino; banco só local; 3 runs v1 preliminares e não comparáveis | Mostrar a interface local na defesa |
| Testes | Sim | 116 testes (pytest) passando; num clone sem dados, 112 passam e 4 são ignorados | Atendido | — (a mensagem de skip lista os arquivos de dados ausentes, informa que são saídas do pipeline DVC e indica `dvc pull` com um remote acessível, porque não há remote compartilhado, ou `dvc repro` com o RAW presente) | — |
| API | Sim | `src/api/main.py`: `/health`, `/generate` (400/422), `/docs`; inferência real com o checkpoint oficial | Atendido | — | — |
| Docker | Sim | `Dockerfile` construído e executado; healthy; endpoints validados | Atendido | Imagem não publicada (não exigido) | — |
| Monitoramento (drift, Prometheus, Grafana, Kubernetes) | Sim (explicar) | Busca no código: **não implementado**; só `/health` e logs | Pendente | Não é exigido como implementação pelo guia | Apresentar como plano (README, seção 7.5) |
| Entrega (`ENTREGA_IA.json` na raiz) | Sim | Arquivo **ausente**; formato não definido no guia nem no projeto | Pendente | Schema desconhecido | Obter o schema com o professor ou responsável pelo painel antes de criar |

**Apresentação e defesa individual (3,00 no guia)**: Pendente. Faltam slides ou roteiro de telas, o ensaio da demonstração e as respostas. Um rascunho do roteiro e das respostas baseadas em evidências está no README, seção 14.

---

## Estrutura da Apresentação Oral
Tempo total: 10 a 12 minutos.
Roteiro obrigatório de 10 telas:
1. Problema
2. Origem dos dados e os 5 Vs
3. Pipeline e camadas de dados (RAW, PROCESSED, CURATED)
4. Qualidade, deduplicação e separação de partições
5. Arquitetura do modelo e baseline de bigramas
6. Treinamento e dinâmica de convergência
7. Experimentos comparativos e resultados
8. MLOps e reprodutibilidade (Git, DVC, MLflow, Docker)
9. Aplicação funcionando (demonstração ao vivo da API)
10. Limitações, ética e conclusão

---

## Perguntas da Banca

Guia de preparação para arguição da banca examinadora com respostas técnicas do projeto.

### 1. O que são os 5 Vs no meu dataset?
**Minha resposta:**

### 2. Por que batch ou streaming?
**Minha resposta:**

### 3. Que transformações ocorreram entre RAW e CURATED?
**Minha resposta:**

### 4. Como evitei que o teste contaminasse o treino?
**Minha resposta:**

### 5. Qual baseline minha IA superou (ou não)?
**Minha resposta:**

### 6. Onde aparecem forward, loss, backward e optimizer.step() no código?
**Minha resposta:**

### 7. Que evidência prova que o modelo aprendeu algo?
**Minha resposta:**

### 8. Qual foi o resultado no teste reservado?
**Minha resposta:**

### 9. O que o MLflow registrou em três execuções?
**Minha resposta:**

### 10. Qual a diferença entre Git e DVC neste projeto?
**Minha resposta:**

### 11. Como alguém executa o projeto em outro computador?
**Minha resposta:**

### 12. A API usa os pesos treinados ou devolve resposta fixa?
**Minha resposta:**

### 13. Qual experimento falhou e por quê?
**Minha resposta:**

### 14. Quais os limites e riscos do modelo?
**Minha resposta:**

### 15. O que fiz eu e o que veio do código base do professor?
**Minha resposta:**

### 16. O que mudaria com mais tempo?
**Minha resposta:**
