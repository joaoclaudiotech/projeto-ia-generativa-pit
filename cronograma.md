# Cronograma de Execução

Planejamento operacional para o desenvolvimento do projeto integrador (14/11/2026 a 18/12/2026).
- Ritmo de trabalho: no máximo 1,5 h por dia, com folga aos domingos.
- Meta de conclusão técnica: 15/12/2026.
- Janela de entrega final: 16/12/2026 a 18/12/2026 (confirmar data exata com o professor).

---

## Situação atual (atualizada em 01/12/2026)

Status por área. Algumas atividades foram concluídas fora da ordem diária planejada nas tabelas abaixo, cujas caixas não foram marcadas dia a dia.

| Área | Status | Evidência / pendência |
| :--- | :--- | :--- |
| Coleta e análise dos dados | Concluído | 2 fontes em `data/raw/`, com proveniência e SHA-256 em `data/manifest.json`. A licença da compilação do IBGE ainda precisa ser confirmada. |
| Preparação | Concluído | RAW, PROCESSED e CURATED: 130.254 registros e 129.837 nomes únicos; treino, validação e teste com 104.044 / 13.108 / 13.102. Divisão agrupada por nome, **não estratificada**. A regeneração numa cópia isolada produziu os mesmos bytes. |
| Versionamento | Parcialmente concluído | Git: 14 commits, repositório público. Dados: `data/raw.dvc` e `dvc.lock`, com as mudanças de DVC ainda aguardando commit. Checkpoints no Git. |
| Treinamento | Concluído | Bigrama e Transformer treinados do zero. Modelo oficial: `models/experiments_v2/transformer_lr_1e-3_v2.pt`, época 11, 28.836 parâmetros. |
| Experimentos | Concluído | Learning rate v2, modelo maior e ablação sem condição (os 3 previstos), comparados pela validação. Uma única seed; convergência não comprovada. |
| Avaliação | Parcialmente concluído | Teste final feito uma única vez no modelo oficial: macro 2,050700, token 1,990445. Avaliação qualitativa e heurística feitas. A avaliação humana cega não foi realizada; ela não é exigida pela rubrica. |
| API | Concluído | FastAPI com `/health`, `/generate`, `/docs` e interface web, carregando o checkpoint oficial. |
| Docker | Concluído | `Dockerfile` construído e validado localmente. A imagem não foi publicada em registry. |
| DVC | Parcialmente concluído | `dvc.yaml` e `dvc.lock` criados (estágios `prepare_data` e `build_tokenizer`) e backup local validado, ainda **aguardando commit**. Não há remote compartilhado. |
| Documentação | Parcialmente concluído | README, rubrica (com a matriz de evidências do guia de estudo) e cronograma atualizados. Rascunho do roteiro e das respostas no README, seção 14. As 16 respostas da rubrica ainda estão em branco. |
| Entrega | Pendente | O repositório no GitHub é público. Falta o `ENTREGA_IA.json` na raiz: o formato não é conhecido e o schema precisa ser obtido com o professor ou responsável pelo painel. O commit das mudanças de DVC e da documentação também está pendente. |
| Apresentação e defesa | Pendente | Faltam slides ou roteiro de telas, o ensaio cronometrado (10 a 12 minutos, segundo o guia, a confirmar com o professor) e o ensaio da demonstração. A data exata da apresentação **não está confirmada**. |

A **entrega técnica** está concluída quanto ao código, aos dados, ao modelo, à avaliação, à API e ao Docker, mas ainda faltam os commits pendentes e o `ENTREGA_IA.json`. A **preparação da apresentação** está pendente.

---

## Semana 1: Entender o MiniGPT (14/11 a 20/11/2026)

| Data | Dia | Atividade | Tempo | Feito |
| :--- | :--- | :--- | :--- | :---: |
| 14/11/2026 | Sábado | Folga | 0 h | [ ] |
| 15 a 18/11/2026 | Domingo a Quarta | Pacote de Recuperação (tarefa única):<br>1. Rodar o código do professor e anotar a saída de cada seção<br>2. Tokens: stoi/itos, encode/decode<br>3. Loss inicial vs ln(\|V\|) e shapes<br>4. Atenção: Q, K, V, máscara causal, softmax, matriz de atenção | ~4 h | [ ] |
| 19/11/2026 | Quinta-feira | Multi-head, FeedForward, residual, LayerNorm, bloco Transformer | 1,5 h | [ ] |
| 20/11/2026 | Sexta-feira | Forward/backward, norma dos gradientes, resumo de 1 página | 1,5 h | [ ] |

---

## Semana 2: Problema, dados e baseline (21/11 a 27/11/2026)

| Data | Dia | Atividade | Tempo | Feito |
| :--- | :--- | :--- | :--- | :---: |
| 21/11/2026 | Sábado | Escolher temas/rótulos; escrever problema, entrada, saída, métrica e hipóteses | 1,5 h | [ ] |
| 22/11/2026 | Domingo | Folga | 0 h | [ ] |
| 23/11/2026 | Segunda-feira | Coletar fontes | 1,5 h | [ ] |
| 24/11/2026 | Terça-feira | Limpar, esquema unificado tema\|rótulo\|nome (RAW, PROCESSED, CURATED), manifest.json com 5 Vs, licença e justificativa de batch | 1,5 h | [ ] |
| 25/11/2026 | Quarta-feira | Repositório, venv, estrutura, requirements | 1,5 h | [ ] |
| 26/11/2026 | Quinta-feira | Deduplicar antes do split; split treino/validação/teste estratificado por rótulo, sem vazamento | 1,5 h | [ ] |
| 27/11/2026 | Sexta-feira | Baseline de bigramas por rótulo e métrica (loss por caractere) | 1,5 h | [ ] |

---

## Semana 3: Modelo treinando (28/11 a 04/12/2026)

| Data | Dia | Atividade | Tempo | Feito |
| :--- | :--- | :--- | :--- | :---: |
| 28/11/2026 | Sábado | Migrar MiniGPT para .py com meus dados e tokens especiais | 1,5 h | [ ] |
| 29/11/2026 | Domingo | Folga | 0 h | [ ] |
| 30/11/2026 | Segunda-feira | val_loss e curvas | 1,5 h | [ ] |
| 01/12/2026 | Terça-feira | Primeiro treino, seed e checkpoint | 1,5 h | [ ] |
| 02/12/2026 | Quarta-feira | Geração com temperatura e top-k | 1,5 h | [ ] |
| 03/12/2026 | Quinta-feira | Treino completo e diagnóstico | 1,5 h | [ ] |
| 04/12/2026 | Sexta-feira | Comparar com baseline; analisar 10 nomes gerados | 1,5 h | [ ] |

---

## Semana 4: MLOps e produto (05/12 a 11/12/2026)

| Data | Dia | Atividade | Tempo | Feito |
| :--- | :--- | :--- | :--- | :---: |
| 05/12/2026 | Sábado | MLflow | 1,5 h | [ ] |
| 06/12/2026 | Domingo | Folga | 0 h | [ ] |
| 07/12/2026 | Segunda-feira | 3 experimentos (referência pequena; modelo maior; SEM rótulo como ablação) | 1,5 h | [ ] |
| 08/12/2026 | Terça-feira | DVC (dvc.yaml e dvc.lock) | 1,5 h | [ ] |
| 09/12/2026 | Quarta-feira | pytest e /health | 1,5 h | [ ] |
| 10/12/2026 | Quinta-feira | Escolher checkpoint pela validação e rodar o teste reservado UMA vez | 1,5 h | [ ] |
| 11/12/2026 | Sexta-feira | API FastAPI (/health, /generate, /docs) carregando o best.pt real | 1,5 h | [ ] |

---

## Semana 5: Fechamento (12/12 a 18/12/2026)

| Data | Dia | Atividade | Tempo | Feito |
| :--- | :--- | :--- | :--- | :---: |
| 12/12/2026 | Sábado | Interface mínima (opcional se /docs bastar) | 1,5 h | [ ] |
| 13/12/2026 | Domingo | Slides no roteiro de 10 telas | 1,5 h | [ ] |
| 14/12/2026 | Segunda-feira | Docker | 1,5 h | [ ] |
| 15/12/2026 | Terça-feira | README e relatório final (PROJETO PRONTO) | 1,5 h | [ ] |
| 16/12/2026 | Quarta-feira | Reprodução em pasta limpa | 1,5 h | [ ] |
| 17/12/2026 | Quinta-feira | Ensaio com as 16 perguntas da banca | 1,5 h | [ ] |
| 18/12/2026 | Sexta-feira | Reserva / entrega | 1,5 h | [ ] |

---

## Gestão de Riscos e Ordem de Corte

Caso ocorram atrasos durante a execução, a ordem estrita de corte de escopo é:
1. Docker (executar em ambiente local isolado via venv).
2. Interface visual complementar (manter estritamente a documentação interativa da API via `/docs`).
3. DVC avançado (manter o versionamento básico dos dados sem automações complexas de pipeline).

### O que NÃO pode ser cortado sob nenhuma hipótese:
- Baseline de bigramas.
- Monitoramento de `val_loss`.
- 3 experimentos comparativos (referência pequena, modelo maior e ablação sem rótulo).
- Avaliação única no conjunto de teste reservado.
- Pipeline com camadas de dados RAW, PROCESSED e CURATED.
- API carregando os pesos reais (`best.pt`).
- Demonstração ao vivo da geração condicional.
- Documentação completa no `README.md`.

---

## Observação Importante
Confirmar com o professor a data exata da apresentação/entrega dentro da janela prevista (16, 17 ou 18/12/2026).
