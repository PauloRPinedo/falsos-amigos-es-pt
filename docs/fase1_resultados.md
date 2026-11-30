# Fase 1 — Resultados

Relatório da Fase 1 de [`projeto.md`](projeto.md): preparação dos dados, análise exploratória,
baseline de Castro et al. (2018) e avaliação da recuperação cross-lingual.

## Como reproduzir

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python src/download_data.py          # ~1,2 GB (vetores MUSE) + Tatoeba + lista anotada
cd notebooks
../.venv/bin/jupytext --to ipynb --execute 01_eda.py
../.venv/bin/jupytext --to ipynb --execute 02_baseline.py
../.venv/bin/jupytext --to ipynb --execute 03_recuperacao.py   # baixa o LaBSE (~1,8 GB); ~12 min em CPU
```

- Código compartilhado: `src/ffcore.py`. Notebooks: `notebooks/*.py` (formato percent) e os `.ipynb` executados.
- Tabelas: `results/tables/*.md|csv`. Figuras: `results/figures/*.png`. Semente: 42.
- Ambiente usado: Python 3.13, só CPU (8 núcleos, 11 GB de RAM).

## 1.1 Ambiente e dados

| Recurso | Origem | Tamanho |
|---|---|---|
| Lista anotada (Sepúlveda & Aluísio, 2011) | repositório `pln-fing-udelar/false-friends` | 962 pares |
| Léxico `translations.txt` | idem | 60.226 pares ES–PT |
| Vetores fastText alinhados `wiki.multi.{es,pt}.vec` | MUSE | 200 mil palavras × 300 dim. por língua |
| Dicionários `es-pt.txt` / `pt-es.txt` | MUSE | ~107 mil pares cada |
| Tatoeba ES–PT (v2026-07-08) | OPUS | 70.487 pares de frases |
| LaBSE (`sentence-transformers/LaBSE`) | Hugging Face | modelo pré-treinado |

## 1.2 Análise exploratória (`notebooks/01_eda.ipynb`)

| split | pares | cognato | falso amigo | só tradução |
|---|---:|---:|---:|---:|
| completo | 962 | 338 | 380 | 244 |
| treino | 768 | 267 | 312 | 189 |
| teste | 191 | 69 | 67 | 55 |

- **718 pares binários**, com 5 duplicados (713 únicos). Treino e teste não se sobrepõem.
- **A grafia sozinha não separa as classes — e aponta para o lado errado:** falsos amigos têm grafia
  *mais* parecida que os cognatos (similaridade de edição média 0,888 vs. 0,833; 52% dos falsos amigos
  têm grafia idêntica, contra 36% dos cognatos).
- **O significado separa bem:** o cosseno MUSE entre ES e PT tem média 0,72 nos cognatos e 0,46 nos
  falsos amigos.
- **Cobertura MUSE: 89,3%** dos pares (641 de 718). Ficam de fora palavras raras ou flexionadas
  (*desenvolver-se*, *en_cuanto*, *embaraçada*, muitos derivados com *in-*).
- **Ruído na lista:** há rótulos discutíveis e erros de digitação, por exemplo *fortalecimiento /
  fortalecimiento* (o lado PT está em espanhol), *desgrasado / desgraçado*, *saya / saia* como cognato e
  *jugar / jogar* ou *guitarra / guitarra* como falsos amigos (provavelmente parciais).

![Cosseno MUSE por classe](../results/figures/eda_cos_muse.png)

## 1.3 Baseline de Castro et al. (2018) (`notebooks/02_baseline.ipynb`)

Reimplementação das 3 features do artigo (distância de cosseno, posição no ranking e distância aos 5
vizinhos) com StandardScaler + SVM, sobre os vetores MUSE em vez do word2vec original. A
transformação linear foi testada como identidade (os vetores MUSE já estão alinhados) e aprendida
por mínimos quadrados com `translations.txt`, retirando os 3.744 pares que contêm palavras da lista
(para evitar vazamento).

**Validação cruzada estratificada de 5 folds** (protocolo do artigo; 636 pares únicos cobertos):

| features | classificador | acurácia | ±95% | F1 cognato | F1 falso amigo | F1 macro |
|---|---|---:|---:|---:|---:|---:|
| Classe majoritária | — | 0,527 | — | 0,000 | 0,690 | 0,345 |
| Só grafia (similaridade de edição) | SVM | 0,580 | 0,016 | 0,475 | 0,639 | 0,557 |
| **Castro (MUSE, T = I)** | **SVM** | **0,833** | 0,027 | 0,829 | 0,837 | **0,833** |
| Castro (MUSE, T = I) | Reg. logística | 0,835 | 0,021 | 0,833 | 0,837 | 0,835 |
| Castro (MUSE, T lstsq) | SVM | 0,797 | 0,022 | 0,791 | 0,801 | 0,796 |
| Castro (MUSE, T = I) + grafia | Reg. logística | 0,840 | 0,013 | 0,838 | 0,841 | 0,839 |

**Split oficial treino/teste** (518 / 120 pares cobertos): Castro (MUSE, T = I) + SVM = **0,850** de
acurácia e 0,850 de F1 macro. Tabela completa em `results/tables/baseline_split.md`.

Leitura:

- O baseline adotado para a Fase 2 é **Castro (MUSE, T = I) + SVM: acurácia 83,3% ± 2,7** (validação cruzada).
- O valor fica acima dos 77,28% do artigo, mas **não é diretamente comparável**: a cobertura aqui é de
  89,2%, contra 97,91% no artigo, e os pares que ficam de fora são justamente as palavras raras, que são mais difíceis.
- Aprender T sobre vetores que já estão alinhados piora o resultado (0,797). O alinhamento do MUSE é melhor
  que o mapeamento aprendido com o léxico.
- A grafia acrescenta muito pouco (+0,7 ponto), o que é coerente com a análise exploratória.
- Erros do baseline: 106 de 636 (46 cognatos e 60 falsos amigos), listados em `data/processed/baseline_erros.csv`.

## 1.4 Avaliação da recuperação (`notebooks/03_recuperacao.ipynb`)

**Tradução de palavras ES→PT** (1.500 consultas do dicionário MUSE; candidatas: as 50 mil palavras PT mais frequentes):

| modelo | consultas | n | P@1 | P@5 |
|---|---|---:|---:|---:|
| MUSE (fastText alinhado) | todas | 1500 | **0,811** | **0,907** |
| LaBSE (palavra isolada) | todas | 1500 | 0,773 | 0,890 |
| MUSE (fastText alinhado) | grafia diferente | 667 | **0,732** | **0,852** |
| LaBSE (palavra isolada) | grafia diferente | 667 | 0,490 | 0,753 |

**Tradução de frases Tatoeba** (2.000 pares; busca entre 2.000 frases):

| modelo | direção | P@1 | P@5 |
|---|---|---:|---:|
| MUSE (média dos vetores) | PT→ES | 0,771 | 0,863 |
| MUSE (média dos vetores) | ES→PT | 0,805 | 0,876 |
| **LaBSE (frase)** | PT→ES | **0,991** | **0,998** |
| **LaBSE (frase)** | ES→PT | **0,991** | **0,998** |

Leitura:

- Em **frases**, o LaBSE é muito superior (99% de P@1).
- Em **palavras isoladas**, o MUSE ganha, sobretudo quando a tradução tem grafia diferente
  (73% contra 49% de P@1). Para uma palavra isolada, o LaBSE se apoia muito na forma (subpalavras
  compartilhadas): mais da metade das consultas (55,5%) têm tradução de grafia idêntica, e é aí que ele acerta.

## Implicações para a Fase 2

1. **A hipótese corre risco para a palavra isolada.** Se o LaBSE confunde forma e significado em
   palavras soltas, ele pode tender a juntar justamente os falsos amigos de grafia idêntica. A variante
   **com contexto** (a palavra dentro de frases) deve ser a principal da Fase 2.1, e não um extra.
2. Para obter contexto: frases do Tatoeba ou da Wikipedia que contenham cada palavra, com a média dos
   embeddings de várias frases por palavra.
3. **O baseline a vencer é 83,3% de acurácia e 0,833 de F1 macro** (validação cruzada de 5 folds sobre os 636
   pares cobertos). Para uma comparação justa, o LaBSE deve ser avaliado nos **mesmos 636 pares**, e
   também em todos os 713, já que ele não tem palavras fora do vocabulário.
4. Antes da Fase 2.3, vale revisar os rótulos suspeitos encontrados na análise exploratória.
5. O FAISS não foi necessário até aqui (a busca exata em 50 mil palavras é rápida com numpy). Ele fica
   para a mineração na Wikipedia (Fase 2.2).
