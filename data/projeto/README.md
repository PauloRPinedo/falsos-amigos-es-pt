# Base de dados do projeto

Arquivos pequenos (1,8 MB) que permitem refazer toda a avaliação com `notebooks/projeto_final.ipynb`
no modo rápido, sem baixar os dados brutos. O modo completo (`src/reproduzir_tudo.py`) os recalcula.

| Arquivo | Linhas | Conteúdo |
|---|---|---|
| `pares_rotulados.csv` | 962 | Lista anotada de Sepúlveda Torres & Aluísio (2011). Colunas: `es`, `pt`, `label` (1 cognato, 0 falso amigo, −1 só tradução), `classe`, `split` (treino/teste oficial), `parcial` (está na lista de falsos amigos parciais) |
| `features.csv` | 584 | Pares do subconjunto comum com as 3 features de Castro et al. (2018) em cada representação: `<rep>\|dist`, `<rep>\|ordinal`, `<rep>\|dist_vizinhos` para `BoW + PPMI`, `MUSE (baseline)`, `LaBSE palavra`, `LaBSE contexto`; mais `grafia` (similaridade de edição) |
| `candidatos_mineracao.csv` | 11.605 | Candidatos minerados na Wikipedia, ordenados por `p_falso_amigo`; `cos_muse`, `grafia`, `grafia idêntica`, `tradução no dicionário` (MUSE), frequências e `faixa` de probabilidade |
| `validacao_manual.csv` | 100 | Amostra cega rotulada à mão: contextos BoW, uma frase de cada língua e `rótulo_manual` (falso amigo, parcial, cognato, erro) |
| `validacao_chave.csv` | 100 | Chave da amostra: `p_falso_amigo` e `grafia idêntica` de cada par (escondida durante a rotulação) |
| `erros_muse.csv` | 100 | Erros do baseline MUSE (validação cruzada) com cossenos MUSE e BoW e as palavras de contexto de maior PPMI |

## Origem e licenças

- Lista anotada: Sepúlveda Torres & Aluísio (2011), via
  [pln-fing-udelar/false-friends](https://github.com/pln-fing-udelar/false-friends) (Apache 2.0).
- Features e candidatos derivados de: vetores MUSE (Conneau et al., 2018; CC BY-NC 4.0), LaBSE
  (Feng et al., 2022; Apache 2.0) e Wikipedia 2021 da Leipzig Corpora Collection (Goldhahn et al.,
  2012; CC BY 4.0).
- Rotulação manual e demais arquivos: este projeto (MIT).
