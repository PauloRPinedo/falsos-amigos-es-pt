# Parecidas, mas não iguais

**Minerando falsos amigos português–espanhol com recuperação cross-lingual e classificação**

Projeto final — Aplicações de Aprendizado de Máquina e Mineração de Dados — ICMC-USP

---

## 1. Visão geral

Português e espanhol compartilham muitas palavras com grafia quase igual, mas parte delas tem significado diferente (*falsos amigos*). Este projeto minera esses pares automaticamente a partir de texto: primeiro **recupera**, para cada palavra em PT, sua tradução provável em ES num espaço de embeddings multilíngue; depois **mede** a semelhança de grafia e de significado; e por fim **classifica** cada par como cognato verdadeiro ou falso amigo, usando **agrupamento** para descobrir casos novos.

- **Tipo de dado:** texto (pares de palavras e corpora em PT e ES).
- **Tarefas:** recuperação de informação, classificação e agrupamento.
- **Pergunta de pesquisa:** embeddings multilíngues de frase (LaBSE) detectam falsos amigos melhor que embeddings estáticos alinhados (MUSE)?
- **Hipótese:** representações treinadas com pares de tradução (LaBSE) capturam melhor a distância semântica entre palavras de grafia parecida e, portanto, superam o baseline de Castro et al. (2018) em F1.

## 2. Motivação

| Palavra | em PT | em ES |
|---|---|---|
| esquisito / exquisito | estranho | delicioso |
| embaraçada / embarazada | constrangida | grávida |
| polvo | animal marinho | pó |
| borracha | material de apagar | bêbada |
| apelido / apellido | alcunha | sobrenome |

- Segundo Sepúlveda Torres & Aluísio (2011), cerca de 20% dos cognatos ES–PT são falsos amigos.
- Esses pares enganam estudantes, tradutores e sistemas de tradução automática.
- Uma lista ampla e atualizada de falsos amigos é útil para dicionários, ferramentas de escrita e avaliação de tradutores automáticos.

## 3. Dados

### 3.1 Lista anotada (gold standard)

Fonte: repositório [`pln-fing-udelar/false-friends`](https://github.com/pln-fing-udelar/false-friends) (licença Apache 2.0), pasta `resources/`. Os dados vêm de Sepúlveda Torres & Aluísio (2011).

| Arquivo | Conteúdo |
|---|---|
| `sepulveda2011.txt` | 962 pares no formato `palavra_es palavra_pt rótulo` |
| `sepulveda2011_training.txt` | 768 pares (split de treino) |
| `sepulveda2011_testing.txt` | 191 pares (split de teste) |
| `sepulveda2011_partials.txt` | 39 falsos amigos parciais (ex.: *corrida*, *despacho*) |
| `translations.txt` | ~60 mil pares de tradução ES–PT |

Rótulos:

| Rótulo | Significado | Quantidade |
|---|---|---|
| `1` | cognato verdadeiro (ex.: *abierto / aberto*) | 338 |
| `0` | falso amigo (ex.: *exquisito / esquisito*) | 380 |
| `-1` | só tradução, grafia diferente (ex.: *menú / ementa*); o código original descarta | 244 |

A tarefa de classificação usa, portanto, **718 pares** (rótulos 0 e 1), de forma binária.

### 3.2 Dados complementares

| Recurso | Uso no projeto |
|---|---|
| Dicionários bilíngues MUSE (es–pt) e vetores fastText alinhados | Baseline de embeddings estáticos; avaliação da tradução de palavras |
| Tatoeba PT–ES (disponível no OPUS) | Frases paralelas para medir a recuperação (P@k) |
| Wikipedia PT e ES | Corpus comparável para minerar candidatos novos |
| LaBSE (`sentence-transformers/LaBSE`) | Embeddings multilíngues da proposta |

## 4. Metodologia

```
palavra PT ──► [1. Recuperação] ──► candidatos ES ──► [2. Medição] ──► features ──► [3. Classificação + agrupamento]
                LaBSE / MUSE + FAISS                  grafia × sentido               cognato vs. falso amigo
```

### 4.1 Recuperação
- Representar palavras PT e ES em um espaço comum:
  - **Baseline:** vetores fastText alinhados com MUSE (embeddings estáticos).
  - **Proposta:** LaBSE, testando a palavra isolada e em contexto (frase curta de exemplo).
  - **Variante clássica (bag-of-words de contexto):** para cada palavra, contar as palavras que coocorrem com ela na Wikipedia (janela de ±5), ponderar com PPMI e traduzir as dimensões ES→PT com o dicionário MUSE / `translations.txt` (método de Rapp, 1999, e Fung, 1998). Os pares da lista anotada são retirados do dicionário antes, para evitar vazamento.
  - Assim a comparação cobre três gerações de representação: contagem explícita (BoW + PPMI) → vetores densos estáticos (MUSE, que segundo Levy & Goldberg, 2014, equivalem a fatorar a matriz PMI) → vetores contextuais (LaBSE).
- Indexar o vocabulário ES com FAISS e buscar os *k* vizinhos mais próximos de cada palavra PT.

### 4.2 Medição (features de cada par)
- Distância de edição normalizada (semelhança de grafia).
- Similaridade de cosseno entre os embeddings (semelhança de significado).
- Posição do par no ranking de vizinhos (feature usada por Castro et al.).
- Frequência das palavras no corpus.
- Na variante BoW, as palavras de contexto de maior peso PPMI de cada lado, usadas para explicar a decisão (não como feature).

### 4.3 Classificação e agrupamento
- Classificador binário (regressão logística e SVM) sobre as features: cognato vs. falso amigo.
- Agrupamento (k-means ou HDBSCAN) dos pares minerados para encontrar grupos de candidatos a falsos amigos fora da lista anotada.

## 5. Avaliação

| Etapa | Métrica | Dados |
|---|---|---|
| Recuperação | P@1 e P@5, comparando LaBSE e MUSE | Tatoeba PT–ES e dicionário MUSE |
| Classificação | Acurácia e F1 contra o baseline de Castro et al. (2018) | Split de teste de Sepúlveda (191 pares) |
| Agrupamento | Análise qualitativa dos falsos amigos novos | Candidatos minerados na Wikipedia |

- **Baseline:** reimplementação do método de Castro et al. (2018) com embeddings estáticos alinhados.
- **Validação manual:** amostra dos candidatos novos revisada por falante nativo de espanhol.

## 6. Plano de trabalho

### Fase 1 — Preparação e baseline ✅

Concluída. Resultados em [`fase1_resultados.md`](fase1_resultados.md).

**1.1 Ambiente e dados**
- [x] Configurar o ambiente (Colab ou local) com bibliotecas atuais: `numpy`, `scikit-learn`, `sentence-transformers`, `faiss-cpu`, `rapidfuzz`.
- [x] Baixar a lista anotada do repositório, os dicionários e vetores MUSE, o Tatoeba PT–ES e os modelos.
- **Entregável:** notebook de carga dos dados funcionando.

**1.2 Análise exploratória**
- [x] Distribuição dos rótulos, cobertura dos pares nos vocabulários dos modelos.
- [x] Relação entre distância de edição e rótulo (gráficos).
- **Entregável:** notebook de EDA com gráficos e observações.

**1.3 Baseline (Castro et al., 2018)**
- [x] Reimplementar o método em Python atual (o código original usa dependências de 2016–2018).
- [x] Treinar e avaliar no split oficial de treino/teste.
- **Entregável:** tabela com acurácia e F1 do baseline.

**1.4 Avaliação da recuperação**
- [x] Medir P@1 e P@5 de MUSE e LaBSE no Tatoeba PT–ES e no dicionário MUSE.
- **Entregável:** tabela comparativa de recuperação.

### Fase 2 — Proposta, mineração e entrega ✅

Concluída. Resultados em [`fase2_resultados.md`](fase2_resultados.md); relatório final em formato de artigo em [`relatorio.pdf`](relatorio.pdf) (fonte em `paper/`; versão estendida em [`relatorio.md`](relatorio.md)) e apresentação final de 14 slides.

**2.1 Classificação com LaBSE**
- [x] Gerar as features com LaBSE (palavra isolada e em contexto).
- [x] Construir os vetores BoW de contexto (coocorrência ±5, PPMI, ~20 mil palavras de contexto, amostra da Wikipedia), mapear as dimensões ES→PT com o dicionário (sem os pares da lista) e gerar as mesmas features de Castro.
- [x] Treinar os classificadores e comparar com o baseline no mesmo split.
- **Entregável:** tabela grafia × BoW + PPMI × MUSE × LaBSE e resposta à pergunta de pesquisa; exemplos das palavras de contexto que diferenciam cada falso amigo.

**2.2 Mineração de candidatos novos**
- [x] Extrair vocabulário da Wikipedia PT/ES e gerar pares de grafia parecida.
- [x] Aplicar o classificador e agrupar os candidatos.
- **Entregável:** lista ranqueada de candidatos a falsos amigos.

**2.3 Validação manual e análise de erros**
- [x] Revisar manualmente uma amostra dos candidatos e estimar a precisão (100 pares, `results/validacao_manual.csv`).
- [x] Analisar os erros do classificador (ex.: falsos amigos parciais), usando as palavras de contexto do BoW para explicar cada erro.
- **Entregável:** precisão estimada e exemplos comentados.

**2.4 Relatório e apresentação**
- [x] Escrever o relatório final (introdução, trabalhos relacionados, método, resultados, conclusão): [`relatorio.md`](relatorio.md).
- [x] Preparar a apresentação final (14 slides com notas do apresentador).
- **Entregável:** relatório, slides e código organizado.

## 7. Estrutura sugerida do repositório

```
projeto/
├── data/        # dados brutos e processados (fora do git se forem grandes)
├── notebooks/   # EDA, baseline, experimentos
├── src/         # funções reutilizáveis (features, recuperação, classificação)
├── results/     # tabelas, gráficos, listas de candidatos
└── docs/        # proposta, este documento, relatório
```

## 8. Riscos e mitigações

| Risco | Mitigação |
|---|---|
| Código original de 2018 com dependências antigas (gensim 0.13, numpy 1.14) | Reimplementar o baseline em Python atual usando só os dados do repositório |
| Lista anotada pequena (718 pares) | Ampliar com pares minerados e validação manual; usar validação cruzada |
| Palavras da lista fora do vocabulário dos modelos | Medir a cobertura na Fase 1.2 e reportar quantos pares foram excluídos |
| LaBSE é treinado para frases, não palavras | Comparar palavra isolada e palavra em contexto |
| Falsos amigos parciais (sentido em comum e sentido diferente) | Tratar separadamente na análise de erros |
| BoW de contexto caro de calcular e esparso para palavras raras | Limitar o vocabulário de contexto (~20 mil palavras) e usar uma amostra da Wikipedia; matrizes esparsas (`scipy.sparse`) |

## 9. Referências

1. Sepúlveda Torres, L. & Aluísio, S. M. (2011). *Using machine learning methods to avoid the pitfall of cognates and false friends in Spanish-Portuguese word pairs*. STIL 2011. <https://aclanthology.org/W11-4508/>
2. Castro, S., Bonanata, J. & Rosá, A. (2018). *A High Coverage Method for Automatic False Friends Detection for Spanish and Portuguese*. VarDial @ COLING 2018. <https://aclanthology.org/W18-3903/> — código: <https://github.com/pln-fing-udelar/false-friends>
3. Conneau, A., Lample, G. et al. (2018). *Word Translation Without Parallel Data*. ICLR 2018. <https://arxiv.org/abs/1710.04087>
4. Artetxe, M. & Schwenk, H. (2019). *Massively Multilingual Sentence Embeddings for Zero-Shot Cross-Lingual Transfer and Beyond*. TACL. <https://aclanthology.org/Q19-1038/>
5. Feng, F. et al. (2022). *Language-agnostic BERT Sentence Embedding*. ACL 2022. <https://aclanthology.org/2022.acl-long.62/>
6. Rapp, R. (1999). *Automatic Identification of Word Translations from Unrelated English and German Corpora*. ACL 1999. <https://aclanthology.org/P99-1067/>
7. Fung, P. (1998). *A Statistical View on Bilingual Lexicon Extraction: From Parallel Corpora to Non-parallel Corpora*. AMTA 1998.
8. Levy, O. & Goldberg, Y. (2014). *Neural Word Embedding as Implicit Matrix Factorization*. NeurIPS 2014.
