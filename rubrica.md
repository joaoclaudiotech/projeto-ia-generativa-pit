# Rubrica de Avaliação Oficial

Critérios oficiais de avaliação do projeto integrador (nota máxima: 10,0 pontos, sendo 7,0 do projeto prático e 3,0 da apresentação e defesa oral).
Esta rubrica substitui qualquer versão preliminar anterior.

---

## Critérios Eliminatórios ("Não atende IA do zero")
As seguintes práticas desqualificam o projeto quanto à exigência de construção própria:
- Interface chamando API comercial de terceiros.
- Utilização de modelo pré-treinado como núcleo do projeto.
- Métricas de desempenho inventadas ou não calculadas a partir de dados reais.
- Treinar o modelo utilizando dados da partição de teste (vazamento de dados).
- API que devolve respostas estáticas ou fixas em vez de executar inferência real com os pesos treinados.

---

## Tabela de Avaliação

| Bloco | Item | Pontos máx. | Evidência no repositório (arquivo/pasta esperada) | Status |
| :--- | :--- | :---: | :--- | :---: |
| **Big Data + Eng. de Dados** | Origem / 5 Vs | 0,40 | `data/manifest.json`, `README.md` | Não iniciado |
| **Big Data + Eng. de Dados** | Pipeline e camadas | 0,60 | `data/raw/`, `data/processed/`, `data/curated/`, `src/data/` | Não iniciado |
| **Big Data + Eng. de Dados** | Qualidade / splits / leakage | 0,55 | `src/data/`, relatórios/scripts de split estratificado sem vazamento | Não iniciado |
| **Big Data + Eng. de Dados** | Formatos e processamento | 0,35 | `src/data/`, `data/processed/`, scripts de padronização | Não iniciado |
| **IA própria** | Baseline | 0,45 | `src/models/`, `reports/metrics/` (baseline de bigramas) | Não iniciado |
| **IA própria** | Arquitetura e treino dos pesos | 0,90 | `src/models/`, `src/training/` (Transformer e treinamento próprio) | Não iniciado |
| **IA própria** | Treino / validação | 0,70 | `src/training/`, `reports/figures/` (curvas de loss de treino e validação) | Não iniciado |
| **IA própria** | Comparação de experimentos e teste final | 0,65 | `reports/metrics/` (3 experimentos comparados e teste final avaliado uma única vez) | Não iniciado |
| **IA própria** | Checkpoint / inferência | 0,40 | `models/best.pt` com metadados de configuração, scripts de geração (temperatura e top-k) | Não iniciado |
| **MLOps + produto** | Git / README / ambiente | 0,40 | Repositório Git estruturado, `README.md`, `requirements.txt` | Não iniciado |
| **MLOps + produto** | MLflow | 0,40 | MLflow com registro de pelo menos 3 runs (parâmetros, métricas e artefatos) | Não iniciado |
| **MLOps + produto** | DVC | 0,30 | `dvc.yaml`, pasta `.dvc/`, `dvc.lock` | Não iniciado |
| **MLOps + produto** | API / interface | 0,35 | `src/api/` (FastAPI com endpoints `/health`, `/generate`, `/docs`) | Não iniciado |
| **MLOps + produto** | Testes / saúde | 0,30 | `tests/` (testes automatizados com pytest validando `/health` e geração) | Não iniciado |
| **MLOps + produto** | Docker | 0,25 | `Dockerfile` funcional e instruções de execução do container | Não iniciado |
| **Apresentação e defesa** | Problema | 0,35 | Slides da apresentação (Tela 1), contextualização no `README.md` | Não iniciado |
| **Apresentação e defesa** | Dados | 0,65 | Slides da apresentação (Telas 2, 3 e 4), defesa técnica dos 5 Vs e pipeline | Não iniciado |
| **Apresentação e defesa** | IA / treino | 0,70 | Slides da apresentação (Telas 5, 6 e 7), explicação de atenção, forward/backward e curvas | Não iniciado |
| **Apresentação e defesa** | MLOps | 0,60 | Slides da apresentação (Tela 8), evidências de reprodutibilidade e rastreabilidade | Não iniciado |
| **Apresentação e defesa** | Demonstração | 0,45 | Demonstração prática ao vivo (Tela 9) consumindo a API com `best.pt` real | Não iniciado |
| **Apresentação e defesa** | Respostas individuais | 0,25 | Segurança e domínio técnico nas respostas às 16 perguntas da banca | Não iniciado |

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
