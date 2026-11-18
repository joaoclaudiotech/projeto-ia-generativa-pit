# Cronograma de Execução

Planejamento operacional para o desenvolvimento do projeto integrador (14/11/2026 a 18/12/2026).
- Ritmo de trabalho: no máximo 1,5 h por dia, com folga aos domingos.
- Meta de conclusão técnica: 15/12/2026.
- Janela de entrega final: 16/12/2026 a 18/12/2026 (confirmar data exata com o professor).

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
