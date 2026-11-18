# Gerador Condicional de Nomes

Projeto integrador do 3º período do curso Superior de Tecnologia em Inteligência Artificial da Faculdade PIT, integrando as disciplinas de Big Data, Engenharia de Dados, MLOps e Redes Neurais/Deep Learning.

Aluno: João Cláudio

## Objetivo
Aprender na prática como se constrói um modelo de linguagem pequeno (Small Language Model / MiniGPT) do zero, compreendendo todo o processo: tokenização, atenção causal, arquitetura Transformer, rotinas de forward e backward, treinamento em CPU, validação e ciclo de vida de MLOps.

## Conceitos-chave
- **Tokens:** Unidades mínimas de texto processadas pela rede; neste projeto, a tokenização opera no nível de caracteres individuais, com inclusão de tokens especiais para controle de contexto e término. [Espaço para completar: ]
- **Atenção:** Mecanismo de atenção autorregressiva (Scaled Dot-Product Self-Attention) com máscara causal, calculando a relação entre consultas (Q) e chaves (K) para ponderar valores (V) apenas em posições anteriores. [Espaço para completar: ]
- **Transformer:** Arquitetura neural baseada em blocos empilhados contendo atenção multi-cabeça (Multi-Head Attention), conexões residuais, normalização de camada (LayerNorm) e redes neurais diretas (FeedForward). [Espaço para completar: ]
- **Forward e Backward:** No forward, os dados de entrada atravessam as camadas para calcular as probabilidades e a perda; no backward, os gradientes da perda em relação aos parâmetros são obtidos via backpropagation para atualização dos pesos pelo otimizador. [Espaço para completar: ]
- **Loss de próximo token:** Função de perda de entropia cruzada (Cross-Entropy Loss) calculada comparando a distribuição predita para a posição t com o token real presente na posição t+1. [Espaço para completar: ]

## A IA
O projeto consiste em um gerador condicional de nomes personalizado pelo perfil do usuário. O usuário escolhe um tema e responde a uma pergunta de perfil; a aplicação mapeia as respostas em um rótulo estruturado (tag) e o modelo gera um nome condicionado a esse rótulo.

- **Exemplos de temas e perguntas:**
  - Tema bíblico: pergunta sobre grupo de livros preferido (ex.: poesia, evangelhos).
  - Tema fantasia/Harry Potter: pergunta sobre casa preferida.
  - Tema nomes brasileiros: pergunta sobre estilo de preferência (tradicional, moderno ou regional).
  - Quantidade final de temas: a confirmar até 21/11/2026 (meta: 3 temas).
- **Formato dos dados:** Uma linha por registro contendo o rótulo prefixado e o nome, no formato `<tema|rotulo> Nome` (exemplo: `<biblico|poesia> Salomão`).
- **Tokens especiais:** Os rótulos entram no vocabulário como tokens especiais de controle, acompanhados por um token de fim de sequência (`<eos>`).
- **Separação de responsabilidades (Importante):** O questionário de perfil e a lógica de conversão de respostas em rótulos são regras determinísticas da aplicação (software convencional), e não fazem parte da rede neural. A rede neural atua estritamente na geração probabilística dos caracteres do nome a partir do rótulo fornecido como entrada.
- **Limitação assumida:** O modelo gera nomes inspirados nos padrões aprendidos, podendo gerar combinações inéditas que não constam nas fontes originais.
- **Propriedade intelectual e dados:** Textos protegidos por direitos autorais não serão versionados; todas as fontes e licenças das listas de nomes serão explicitamente documentadas.

## Resumo do Plano (5 Fases)
Para o detalhamento diário de atividades, consulte [cronograma.md](cronograma.md). Para critérios de avaliação e status de entrega, consulte [rubrica.md](rubrica.md).
- **Fase 1 (Semana 1 - 14/11 a 20/11/2026):** Entendimento do MiniGPT base (tokens, shapes, máscara causal, blocos Transformer e gradientes).
- **Fase 2 (Semana 2 - 21/11 a 27/11/2026):** Definição do escopo, coleta e pipeline de dados (RAW/PROCESSED/CURATED), splits sem vazamento e baseline de bigramas.
- **Fase 3 (Semana 3 - 28/11 a 04/12/2026):** Modularização do código, rotinas de validação, primeiro treino com checkpoint e amostragem com temperatura e top-k.
- **Fase 4 (Semana 4 - 05/12 a 11/12/2026):** Rastreamento de experimentos com MLflow, versionamento com DVC, testes com pytest, avaliação no teste reservado e API FastAPI.
- **Fase 5 (Semana 5 - 12/12 a 18/12/2026):** Containerização Docker, documentação final, preparação dos slides em 10 telas, ensaio da banca e entrega.

## Progresso
- [ ] Semana 1: Entender o MiniGPT
- [ ] Semana 2: Problema, dados e baseline
- [ ] Semana 3: Modelo treinando
- [ ] Semana 4: MLOps e produto
- [ ] Semana 5: Fechamento

## Estrutura de Pastas Planejada
```text
.
├── anotacoes/            # Registros semanais e anotações diárias de estudo
├── data/
│   ├── raw/              # Dados brutos coletados das fontes originais
│   ├── processed/        # Dados limpos e padronizados no esquema tema|rótulo|nome
│   └── curated/          # Dados finais deduplicados e divididos em treino/validação/teste
├── models/               # Pesos treinados e checkpoints exportados (ex.: best.pt)
├── reports/
│   ├── figures/          # Gráficos de treinamento e curvas de aprendizado
│   └── metrics/          # Arquivos de métricas comparativas e avaliação final
├── src/
│   ├── api/              # Implementação da API FastAPI (/health, /generate, /docs)
│   ├── data/             # Scripts de ingestão, limpeza, validação e split estratificado
│   ├── models/           # Módulos da arquitetura Transformer e baseline de bigramas
│   └── training/         # Rotinas de treinamento, otimização e geração de texto
└── tests/                # Testes automatizados de unidade e integração
```

## Como Executar
(a preencher)

## Limitações e Uso Responsável
(a preencher)
