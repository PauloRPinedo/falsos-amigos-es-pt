# DESIGN — Arquitetura e funcionamento

Como o projeto está organizado, como os dados fluem e por que cada decisão foi tomada.
Visão geral e avaliação crítica em [`REVIEW.md`](REVIEW.md).

## 1. Princípios

1. **Reprodutível de ponta a ponta:** um script baixa os dados, as versões estão fixadas em `requirements.txt`,
   a semente é 42, e os notebooks são executados por linha de comando com as saídas salvas.
2. **Lógica em módulo, narrativa em notebook:** tudo o que é reutilizado (carga, embeddings, features,
   métricas) fica em `src/ffcore.py`. Os notebooks só orquestram experimentos e mostram resultados.
3. **Notebooks como texto:** a fonte é `notebooks/*.py` no formato *percent* do jupytext (diff legível, fácil
   de revisar). O `.ipynb` é um artefato gerado.
4. **Dados brutos imutáveis:** `data/raw/` nunca é modificado. Os derivados ficam em `data/processed/`
   (cache) e os resultados em `results/`.
5. **Só CPU:** as decisões de escala (50 mil candidatas, 2 mil frases, cache de vetores) cabem num notebook
   comum, com 11 GB de RAM e sem GPU.

## 2. Estrutura de diretórios

```
projeto/
├── README.md
├── requirements.txt
├── src/
│   ├── download_data.py      # Fases 1.1 e 2 — baixa tudo para data/raw/
│   └── ffcore.py             # biblioteca do projeto (carga, embeddings, features, métricas)
├── notebooks/
│   ├── 01_eda.py / .ipynb             # Fase 1.2
│   ├── 02_baseline.py / .ipynb        # Fase 1.3
│   ├── 03_recuperacao.py / .ipynb     # Fase 1.4
│   ├── 04_classificacao.py / .ipynb   # Fase 2.1
│   ├── 05_mineracao.py / .ipynb       # Fase 2.2 (+ amostra da 2.3)
│   ├── 06_validacao.py / .ipynb       # Fase 2.3: precisão e análise de erros
│   └── 07_figuras.py / .ipynb         # Fase 2.4: figuras do relatório
├── data/
│   ├── raw/                  # imutável, baixado por script
│   │   ├── sepulveda/        # lista anotada + translations.txt
│   │   ├── muse/             # vetores alinhados + dicionários
│   │   ├── tatoeba/          # frases paralelas ES–PT
│   │   └── leipzig/          # 1M frases da Wikipedia por língua (Fase 2)
│   └── processed/            # caches .npy e saídas intermediárias
├── results/
│   ├── tables/               # *.csv + *.md (prontos para o relatório)
│   └── figures/              # *.png
└── docs/                     # proposta, plano, resultados, review, design
```

## 3. Fluxo de dados

```
            ┌──────────────── src/download_data.py ────────────────┐
            ▼                        ▼                              ▼
   data/raw/sepulveda/       data/raw/muse/                 data/raw/tatoeba/
   (pares + rótulos,         (.vec 200k×300,                (70k frases ES–PT)
    léxico)                   dicionários)
            │                        │ Embeddings.load_muse()       │
            │                        ▼  (1ª vez: parse → cache)     │
            │               data/processed/muse.{es,pt}.npy         │
            │                        │                              │
            ▼                        ▼                              │
   ┌─────────────────────────────────────────────┐                  │
   │ 01_eda    → rótulos, grafia, cobertura,      │                  │
   │             cosseno por classe               │──► results/      │
   │ 02_baseline → castro_features + SVM/LogReg   │    tables/       │
   │             (validação cruzada e split)      │    figures/      │
   │ 03_recuperacao → P@k em palavras e frases ◄──┼──────────────────┘
   │             (MUSE × LaBSE)                   │
   └─────────────────────────────────────────────┘
                        │
                        ▼
   data/processed/baseline_features.csv, baseline_erros.csv, labse.pt50k.npy
```

## 4. Módulo `src/ffcore.py`

| Grupo | API | Responsabilidade |
|---|---|---|
| Caminhos | `ROOT`, `RAW`, `PROCESSED`, `TABLES`, `FIGURES`, `SEED` | Caminhos absolutos a partir da raiz; semente única |
| Dados | `load_pairs(split, binary)` | Lista de Sepúlveda (`all`/`train`/`test`); `binary=True` descarta o rótulo −1 |
| | `load_translations()` | Léxico ES–PT usado para aprender a transformação linear |
| | `load_muse_dictionary(src, tgt)` | Dicionário bilíngue MUSE (separado por TAB) |
| | `load_tatoeba()` | Frases paralelas alinhadas linha a linha |
| Embeddings | `Embeddings.load_muse(lang)` | Lê o `.vec`, normaliza as linhas e guarda o cache `.npy` |
| | `emb[word]`, `emb[list]`, `word in emb` | Acesso por palavra |
| | `emb.nearest(queries, k, limit)` | k-vizinhos por cosseno, em blocos de 1.024 (limita a memória) |
| | `normalize(x)` | Normalização L2 |
| Features | `edit_similarity(a, b)` | 1 − Levenshtein normalizado (`rapidfuzz`) |
| | `learn_linear_map(src, tgt, lexicon)` | Transformação de Mikolov et al. (2013) por mínimos quadrados |
| | `castro_features(pairs, emb_es, emb_pt, T)` | As 3 features de Castro et al. (2018) |
| Saída | `classification_metrics(y, ŷ)` | Acurácia e F1 por classe e macro |
| | `save_table(df, name)`, `save_figure(fig, name)` | CSV + Markdown; PNG a 150 dpi |

### 4.1 `Embeddings`

- Guarda uma matriz `float32` (V × d) com **linhas de norma 1**, de modo que o cosseno é um produto
  escalar (`queries @ matrix.T`).
- Mantém a ordem do arquivo `.vec`, que é a ordem de frequência. Por isso `matrix[:N]` são as N palavras mais
  frequentes (usado para limitar as candidatas).
- Na primeira leitura, ler o `.vec` (~600 MB de texto) leva cerca de 20 s; com o cache `.npy`, menos de 1 s.

### 4.2 `castro_features` (direção ES→PT)

Para cada par (es, pt), com T a transformação (identidade por padrão, porque o MUSE já está alinhado):

| # | Feature | Cálculo |
|---|---|---|
| 1 | `dist` | 1 − cos(T·v_es, v_pt) |
| 2 | `ordinal` | número de palavras PT w com cos(w, v_pt) > cos(T·v_es, v_pt), menos 1 |
| 3 | `dist_vizinhos` | Σ (1 − cos(T·v_n, v_pt)) para os 5 vizinhos ES mais próximos de v_es |

- A feature 2 usa a definição do artigo (comparar similaridades). O código original de 2018 comparava
  similaridade com distância, o que parece um bug, e não foi reproduzido.
- A feature 2 percorre as 200 mil palavras PT em blocos de 256 pares, para limitar a memória.

### 4.3 Recuperação (`03_recuperacao`)

- Busca exata por produto escalar com numpy (50 mil candidatas é pouco). O FAISS está instalado para a Fase 2.2.
- P@k = fração de consultas com alguma tradução correta entre as k primeiras.
- Frase no MUSE = média normalizada dos vetores das palavras do vocabulário. Frase no LaBSE = embedding da frase inteira.
- Os embeddings LaBSE das 50 mil palavras PT ficam em cache (`labse.pt50k.npy`), porque calculá-los leva cerca de 10 minutos em CPU.

## 5. Protocolo experimental

| Decisão | Escolha | Motivo |
|---|---|---|
| Tarefa | Binária (1 cognato, 0 falso amigo); −1 descartado | Igual ao código e ao artigo de Castro et al. |
| Duplicados | Removidos (718 → 713) | Evitam o mesmo par no treino e no teste da validação cruzada |
| Cobertura | Só pares com as duas palavras no vocabulário MUSE (636) | As features exigem vetores; a cobertura é reportada junto |
| Validação | Validação cruzada estratificada de 5 folds, `shuffle`, semente 42; também o split oficial | Protocolo do artigo e comparação com o split publicado |
| Incerteza | ±1,96·σ/√5 | Mesmo cálculo do código original |
| Classificador | `StandardScaler` + `SVC` (RBF); também `LogisticRegression` | SVM = original; LogReg = verificação de robustez |
| Vazamento | Pares do léxico com palavras da lista retirados antes de aprender T | A transformação não pode ver as palavras avaliadas |
| Métricas | Acurácia (comparável ao artigo) + F1 por classe e macro | As classes são quase balanceadas, mas o F1 mostra se o erro é assimétrico |

## 6. Fase 2 (implementada)

```
                    ┌─► BoW + PPMI (coocorrência ±5, contextos ES → PT pelo dicionário) ─┐
                    ├─► MUSE (baseline)                                                 │
pares (es, pt) ─────┤                                                                   ├─► castro_features ─► SVM/LogReg
                    ├─► LaBSE palavra isolada                                           │   (+ grafia)        + McNemar
                    └─► LaBSE com contexto (média de até 16 frases da Wikipedia) ───────┘

Wikipedia ES/PT (Leipzig, 1M frases) ─► Corpus (tokenizado, cache) ─► 30 mil palavras por língua
   ─► pares com grafia ≥ 0,8 (rapidfuzz.cdist) ─► MUSE + grafia (LogReg) ─► 1 por palavra, sem nomes próprios
   ─► grupos (faixa de probabilidade × grafia idêntica) ─► amostra cega para revisão manual
```

Adições a `ffcore.py` (as funções da Fase 1 não mudaram):

| Função / classe | Papel |
|---|---|
| `tokenize`, `load_sentences` | Tokenização só com letras, em minúsculas; frases Leipzig |
| `Corpus` | Ids das palavras em ordem de frequência + início de cada frase (cache em `data/processed/wiki.*`). `cooccurrence` (matriz esparsa ±janela, sem cruzar frases), `sentences_with` (frases sorteadas com cada palavra), `count` |
| `ppmi` | PPMI com suavização α = 0,75 (Levy, Goldberg & Dagan, 2015) |
| `bow_ppmi_space` | Espaço BoW comum ES–PT: contagens ES somadas na dimensão da tradução PT mais frequente, depois PPMI. Retorna dois `Embeddings`, então `castro_features` funciona sem mudanças |
| `encode_cached` | LaBSE (ou qualquer SentenceTransformer) com cache `.npy` |
| `capitalized_ratio` | Fração de ocorrências com maiúscula fora do início da frase (filtro de nomes próprios) |
| `mcnemar` | McNemar exato (binomial) entre dois classificadores |

Decisões:
- **Mesmo subconjunto para todos** (584 pares: no MUSE e com ≥ 5 ocorrências no corpus), para que as
  diferenças sejam do modelo e não da cobertura.
- **Vocabulário do "ordinal" e dos vizinhos:** MUSE com 200 mil palavras; LaBSE palavra com 50 mil + lista;
  BoW com 10 mil + lista; LaBSE contexto só com a lista. O controle "LaBSE palavra (vocab. da lista)" isola
  esse efeito.
- **FAISS não foi necessário:** a busca exata com numpy e o `cdist` do rapidfuzz cabem em CPU.
- **Mineração com MUSE + grafia:** é o melhor modelo barato. As alternativas não foram melhores e exigiriam
  rodar o LaBSE em dezenas de milhares de palavras.

## 7. Custos de execução (CPU, 8 núcleos)

| Etapa | Tempo | Disco |
|---|---|---|
| `download_data.py` | ~9 min (depende da rede) | 1,2 GB |
| `01_eda` | ~15 s (com cache) | — |
| `02_baseline` | ~40 s | — |
| `03_recuperacao` | ~12 min na 1ª vez (baixa e roda o LaBSE) | 1,9 GB (cache do Hugging Face) |
| `download_data.py` (Wikipedia, Fase 2) | ~2 min | 250 MB |
| `04_classificacao` | ~30 min na 1ª vez (LaBSE: 50 mil palavras ES + 17 mil frases); menos com cache | 400 MB de cache |
| `05_mineracao` | ~7 min | — |
| `06_validacao` | ~1 min | — |
| `07_figuras` | segundos | — |
| `.venv` | — | 1,9 GB |
