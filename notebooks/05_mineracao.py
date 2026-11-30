# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 05 — Mineração de candidatos novos (Fase 2.2)
#
# 1. **Vocabulário:** as 30 mil palavras mais frequentes de cada língua na amostra da Wikipedia
#    (≥ 4 letras e presentes no MUSE).
# 2. **Pares de grafia parecida:** similaridade de edição normalizada ≥ 0,8 (Levenshtein, `rapidfuzz`).
# 3. **Classificador:** o melhor modelo da Fase 2.1 que é barato de aplicar a dezenas de milhares de
#    pares: features de Castro com MUSE + similaridade de grafia, regressão logística, treinado com todos
#    os pares anotados cobertos pelo MUSE. As variantes LaBSE e BoW não superaram o MUSE (notebook 04).
# 4. **Agrupamento e ranking:** um candidato por palavra ES (o de grafia mais parecida), faixas de
#    confiança e grafia idêntica × diferente.
# 5. **Amostra para validação manual (Fase 2.3):** pares sorteados, sem a probabilidade (revisão às cegas),
#    com as palavras de contexto do BoW e uma frase de exemplo de cada língua.
#
# Atenção: entre pares de grafia parecida, a proporção de falsos amigos é muito menor que os 47% da lista
# anotada. A precisão real do ranking só se conhece com a validação manual.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ffcore import (PROCESSED, SEED, TABLES, Corpus, Embeddings, bow_ppmi_space, capitalized_ratio,
                    castro_features, edit_similarity, load_muse_dictionary, load_pairs, load_sentences,
                    save_table)

N_VOCAB = 30_000
MIN_SIM = 0.8
N_VALIDATION = 100
TOP_POOL = 500   # a amostra de validação sai dos 250 mais prováveis de cada grupo
MAX_CAPITALIZED = 0.5

emb_es = Embeddings.load_muse("es")
emb_pt = Embeddings.load_muse("pt")
corpus_es, corpus_pt = Corpus.load("es"), Corpus.load("pt")

# %% [markdown]
# ## 1. Pares de grafia parecida

# %%
def vocab(corpus, emb):
    return [w for w in corpus.vocab if len(w) >= 4 and w in emb.index][:N_VOCAB]


voc_es, voc_pt = vocab(corpus_es, emb_es), vocab(corpus_pt, emb_pt)
found = []
for start in range(0, len(voc_es), 2000):
    sims = cdist(voc_es[start:start + 2000], voc_pt, scorer=Levenshtein.normalized_similarity,
                 score_cutoff=MIN_SIM, workers=-1, dtype=np.float32)
    i, j = np.nonzero(sims)
    found.append(pd.DataFrame({"es": [voc_es[start + a] for a in i], "pt": [voc_pt[b] for b in j],
                               "grafia": sims[i, j]}))
cand = pd.concat(found, ignore_index=True)

annotated = load_pairs("all").drop_duplicates(["es", "pt"])
known = set(zip(annotated.es, annotated.pt))
cand = cand[[k not in known for k in zip(cand.es, cand.pt)]].reset_index(drop=True)
print(f"vocabulário: {len(voc_es)} ES × {len(voc_pt)} PT | pares com grafia ≥ {MIN_SIM}: {len(cand)} "
      f"(fora da lista anotada)")

# %% [markdown]
# ## 2. Classificador treinado com a lista anotada

# %%
train = annotated[annotated.es.isin(emb_es.index) & annotated.pt.isin(emb_pt.index)].reset_index(drop=True)


def features(d):
    edit = np.array([[edit_similarity(a, b)] for a, b in zip(d.es, d.pt)])
    return np.hstack([castro_features(d, emb_es, emb_pt), edit])


model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(features(train), train.label)
print(f"treino: {len(train)} pares anotados")

X = np.vstack([features(cand.iloc[s:s + 5000]) for s in range(0, len(cand), 5000)])
cand["p_falso_amigo"] = model.predict_proba(X)[:, list(model.classes_).index(0)]
cand["cos_muse"] = 1 - X[:, 0]

# %% [markdown]
# ## 3. Agrupamento
# Um candidato por palavra ES e por palavra PT (o de grafia mais parecida; empate → maior probabilidade),
# para que flexões (*cena/cenas*, *cenas/cena*) não repitam o mesmo par.
# Nomes próprios saem pela proporção de maiúsculas no meio da frase (*Helga*, *Melchor*, *Hoover* aparecem
# como vizinhos de grafia de *huelga*, *melhor*, *houver*). O dicionário MUSE indica se o par já é uma
# tradução conhecida. Os grupos de grafia idêntica e diferente são ranqueados separadamente: no primeiro
# estão os falsos amigos clássicos (*reto*, *neta*, *pelos*); no segundo, os ortográficos (*vuelto/vulto*).

# %%
dic = load_muse_dictionary("es", "pt")
in_dic = set(zip(dic.es, dic.pt))
best = (cand.sort_values(["grafia", "p_falso_amigo"], ascending=False)
        .drop_duplicates("es").drop_duplicates("pt").reset_index(drop=True))
cap_es = capitalized_ratio("es", best.es)
cap_pt = capitalized_ratio("pt", best.pt)
best["maiúscula_es"] = best.es.map(cap_es)
best["maiúscula_pt"] = best.pt.map(cap_pt)
proper = (best["maiúscula_es"] > MAX_CAPITALIZED) | (best["maiúscula_pt"] > MAX_CAPITALIZED)
print(f"retirados como nome próprio (> {MAX_CAPITALIZED:.0%} das ocorrências com maiúscula no meio da frase): "
      f"{proper.sum()} de {len(best)}")
best = best[~proper].reset_index(drop=True)
best["grafia idêntica"] = best.es == best.pt
best["tradução no dicionário"] = [k in in_dic for k in zip(best.es, best.pt)]
best["freq_es"] = best.es.map(corpus_es.count)
best["freq_pt"] = best.pt.map(corpus_pt.count)
best["faixa"] = pd.cut(best.p_falso_amigo, [0, 0.5, 0.7, 0.9, 1.0],
                       labels=["cognato provável (<0,5)", "incerto (0,5–0,7)", "provável (0,7–0,9)",
                               "muito provável (≥0,9)"], include_lowest=True)
best = best.sort_values("p_falso_amigo", ascending=False).reset_index(drop=True)
best.to_csv(TABLES / "mineracao_candidatos.csv", index=False)

groups = (best.groupby(["faixa", "grafia idêntica"], observed=True)
          .agg(pares=("es", "size"), no_dicionario=("tradução no dicionário", "mean"))
          .reset_index())
save_table(groups, "mineracao_grupos")
print(f"candidatos após agrupamento: {len(best)}")
groups

# %% [markdown]
# ### Os 20 candidatos mais prováveis de cada grupo

# %%
COLS = ["es", "pt", "p_falso_amigo", "cos_muse", "grafia", "tradução no dicionário", "freq_es", "freq_pt"]
top_ident = best[best["grafia idêntica"]].head(20)[COLS]
top_diff = best[~best["grafia idêntica"]].head(20)[COLS]
save_table(top_ident, "mineracao_top20_identicos")
save_table(top_diff, "mineracao_top20_diferentes")
top_ident

# %%
top_diff

# %% [markdown]
# ## 4. Amostra para validação manual (Fase 2.3)
#
# 100 pares: 50 sorteados entre os 250 mais prováveis de grafia idêntica e 50 entre os 250 mais prováveis
# de grafia diferente, em ordem aleatória e sem a probabilidade.
# Para cada par: as palavras de contexto do BoW + PPMI (ES já traduzido para PT) e uma frase da Wikipedia
# em cada língua. A coluna `rótulo_manual` deve ser preenchida com: `falso amigo`, `parcial`
# (um sentido em comum e outro diferente), `cognato` ou `erro` (nome próprio, palavra estrangeira,
# erro de tokenização).

# %%
sample = pd.concat([best[best["grafia idêntica"] == g].head(TOP_POOL // 2).sample(n=N_VALIDATION // 2, random_state=SEED)
                    for g in (True, False)]).sample(frac=1, random_state=SEED).reset_index(drop=True)

dic_clean = dic[~(dic.es.isin(set(annotated.es)) | dic.pt.isin(set(annotated.pt)))]
bow_es, bow_pt, bow_dims = bow_ppmi_space(
    corpus_es, corpus_pt, dic_clean,
    list(dict.fromkeys(corpus_es.vocab[:10_000] + sample.es.tolist())),
    list(dict.fromkeys(corpus_pt.vocab[:10_000] + sample.pt.tolist())))


def top_contexts(vec, k=8):
    return ", ".join(bow_dims[i] for i in np.argsort(-vec)[:k] if vec[i] > 0)


def example_sentence(lang, corpus, words):
    chosen = corpus.sentences_with(list(dict.fromkeys(words)), 1)
    sentences = load_sentences(lang)
    return [sentences[chosen[w][0]] if w in chosen else "" for w in words]


validation = sample[["es", "pt"]].assign(
    **{"contextos ES (traduzidos)": [top_contexts(bow_es[w]) for w in sample.es],
       "contextos PT": [top_contexts(bow_pt[w]) for w in sample.pt],
       "frase ES": example_sentence("es", corpus_es, sample.es.tolist()),
       "frase PT": example_sentence("pt", corpus_pt, sample.pt.tolist()),
       "cos BoW": [float(bow_es[a] @ bow_pt[b]) for a, b in zip(sample.es, sample.pt)],
       "rótulo_manual": ""})
out = Path.cwd().parent / "results" / "validacao_manual.csv"
if out.exists():
    print(f"{out.name} já existe — não sobrescrito (pode conter rótulos preenchidos)")
else:
    validation.drop(columns="cos BoW").to_csv(out, index=False)
    print(f"salvo: {out.relative_to(Path.cwd().parent)}")
sample[["es", "pt", "p_falso_amigo", "grafia idêntica"]].to_csv(PROCESSED / "validacao_chave.csv", index=False)
validation.head(10)

# %% [markdown]
# A chave com a probabilidade de cada par da amostra fica em `data/processed/validacao_chave.csv`,
# para calcular a precisão depois da revisão sem influenciar quem rotula.
