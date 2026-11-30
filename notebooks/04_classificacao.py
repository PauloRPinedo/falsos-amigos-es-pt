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
# # 04 — Classificação: grafia × BoW + PPMI × MUSE × LaBSE (Fase 2.1)
#
# **Pergunta de pesquisa:** um modelo treinado com pares de tradução (LaBSE) distingue cognatos de falsos
# amigos melhor que embeddings estáticos alinhados (MUSE)?
#
# As mesmas 3 features de Castro et al. (2018) são calculadas com cada representação:
#
# | Representação | Vetor de uma palavra | Vocabulário para o "ordinal" e os vizinhos |
# |---|---|---|
# | **BoW + PPMI** | Coocorrência ±5 na Wikipedia, PPMI, contextos ES traduzidos para PT pelo dicionário | 10 mil palavras mais frequentes + palavras da lista |
# | **MUSE** | fastText alinhado (300d) | 200 mil palavras |
# | **LaBSE (palavra)** | A palavra isolada passada ao LaBSE (768d) | 50 mil palavras mais frequentes + lista |
# | **LaBSE (contexto)** | Média dos vetores LaBSE de até 16 frases da Wikipedia que contêm a palavra | Só as palavras da lista |
#
# Corpus: amostra da Wikipedia de 2021 com 1 milhão de frases por língua (Leipzig Corpora Collection).
# Protocolo igual ao do baseline: validação cruzada estratificada de 5 folds, semente 42, SVM (RBF) e
# regressão logística. Todos os modelos são avaliados **nos mesmos pares**.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ffcore import (PROCESSED, SEED, Corpus, Embeddings, bow_ppmi_space, castro_features,
                    classification_metrics, edit_similarity, encode_cached, load_muse_dictionary,
                    load_pairs, load_sentences, mcnemar, normalize, save_table)

MIN_COUNT = 5          # ocorrências mínimas no corpus para as representações de contexto
N_CONTEXT_SENT = 16    # frases por palavra no LaBSE com contexto
N_BOW_TARGETS = 10_000
N_LABSE_VOCAB = 50_000
NAMES = {1: "cognato", 0: "falso amigo"}

# %% [markdown]
# ## 1. Dados e subconjunto comum

# %%
emb_es = Embeddings.load_muse("es")
emb_pt = Embeddings.load_muse("pt")
corpus_es, corpus_pt = Corpus.load("es"), Corpus.load("pt")

pairs = load_pairs("all").drop_duplicates(["es", "pt"]).reset_index(drop=True)
pairs["freq_es"] = pairs.es.map(corpus_es.count)
pairs["freq_pt"] = pairs.pt.map(corpus_pt.count)
in_muse = pairs.es.isin(emb_es.index) & pairs.pt.isin(emb_pt.index)
in_corpus = (pairs.freq_es >= MIN_COUNT) & (pairs.freq_pt >= MIN_COUNT)
common = in_muse & in_corpus
data = pairs[common].reset_index(drop=True)
y = data.label.to_numpy()

coverage = pd.DataFrame({
    "conjunto": ["pares únicos", "no MUSE", f"≥{MIN_COUNT} ocorrências na Wikipedia (ES e PT)", "subconjunto comum"],
    "pares": [len(pairs), int(in_muse.sum()), int(in_corpus.sum()), int(common.sum())],
    "cognatos": [int((pairs.label == 1).sum()), int((pairs[in_muse].label == 1).sum()),
                 int((pairs[in_corpus].label == 1).sum()), int((data.label == 1).sum())],
})
save_table(coverage, "fase2_cobertura")
coverage

# %% [markdown]
# ## 2. BoW de contexto + PPMI
#
# O dicionário MUSE ES→PT leva cada palavra de contexto ES até a sua tradução PT. Os pares do dicionário
# com palavras da lista avaliada são retirados antes (sem vazamento).

# %%
dic = load_muse_dictionary("es", "pt")
dic = dic[~(dic.es.isin(set(pairs.es)) | dic.pt.isin(set(pairs.pt)))]
targets_es = list(dict.fromkeys(corpus_es.vocab[:N_BOW_TARGETS] + data.es.tolist()))
targets_pt = list(dict.fromkeys(corpus_pt.vocab[:N_BOW_TARGETS] + data.pt.tolist()))
bow_es, bow_pt, bow_dims = bow_ppmi_space(corpus_es, corpus_pt, dic, targets_es, targets_pt)
print(f"dimensões (palavras de contexto PT alcançadas pelo dicionário): {len(bow_dims)} | "
      f"vetores ES: {len(bow_es)} | vetores PT: {len(bow_pt)}")


# %%
def top_contexts(vec, k=8):
    return ", ".join(bow_dims[i] for i in np.argsort(-vec)[:k] if vec[i] > 0)


label_of = {(a, b): NAMES[int(l)] for a, b, l in zip(pairs.es, pairs.pt, pairs.label)}
EXAMPLES = [("exquisito", "esquisito"), ("embarazada", "embaraçada"), ("polvo", "polvo"),
            ("oficina", "oficina"), ("cena", "cena"), ("ciudad", "cidade"), ("historia", "história")]
examples = pd.DataFrame([{"ES": a, "PT": b, "rótulo": label_of.get((a, b), "fora da lista"),
                          "cos BoW": float(bow_es[a] @ bow_pt[b]),
                          "contextos de ES (traduzidos)": top_contexts(bow_es[a]),
                          "contextos de PT": top_contexts(bow_pt[b])}
                         for a, b in EXAMPLES if a in bow_es and b in bow_pt])
save_table(examples, "fase2_bow_exemplos")
examples

# %% [markdown]
# ## 3. LaBSE: palavra isolada e palavra em contexto

# %%
labse = SentenceTransformer("sentence-transformers/LaBSE", device="cpu")
labse.max_seq_length = 128


def labse_vocab(lang, emb, list_words):
    """LaBSE das 50 mil palavras mais frequentes do MUSE + as palavras da lista que faltarem."""
    top = emb.words[:N_LABSE_VOCAB]
    top_set = set(top)
    extra = [w for w in dict.fromkeys(list_words) if w not in top_set]
    vecs = np.vstack([encode_cached(labse, top, cache=f"labse.{lang}{N_LABSE_VOCAB // 1000}k"),
                      encode_cached(labse, extra)])
    return Embeddings(top + extra, vecs)


labse_es = labse_vocab("es", emb_es, pairs.es)
labse_pt = labse_vocab("pt", emb_pt, pairs.pt)


def labse_context(lang, corpus, words):
    """Média dos vetores LaBSE de até N_CONTEXT_SENT frases que contêm cada palavra."""
    chosen = corpus.sentences_with(list(dict.fromkeys(words)), N_CONTEXT_SENT)
    ids = sorted({s for ss in chosen.values() for s in ss})
    sentences = load_sentences(lang)
    vecs = encode_cached(labse, [sentences[i] for i in ids],
                         cache=f"labse.ctx{N_CONTEXT_SENT}.{lang}.{len(ids)}")
    row = {s: i for i, s in enumerate(ids)}
    kept = list(chosen)
    means = np.vstack([vecs[[row[s] for s in chosen[w]]].mean(axis=0) for w in kept])
    return Embeddings(kept, normalize(means)), len(ids)


ctx_es, n_sent_es = labse_context("es", corpus_es, data.es)
ctx_pt, n_sent_pt = labse_context("pt", corpus_pt, data.pt)
print(f"frases codificadas: ES {n_sent_es} | PT {n_sent_pt}")

# Controle: LaBSE da palavra isolada com o mesmo vocabulário pequeno do LaBSE com contexto.
# Separa o efeito do contexto do efeito do tamanho do vocabulário no "ordinal" e nos vizinhos.
iso_es = Embeddings(ctx_es.words, labse_es[ctx_es.words])
iso_pt = Embeddings(ctx_pt.words, labse_pt[ctx_pt.words])

# %% [markdown]
# ## 4. Features

# %%
grafia = np.array([[edit_similarity(a, b)] for a, b in zip(data.es, data.pt)])
feats = {
    "Só grafia": grafia,
    "BoW + PPMI": castro_features(data, bow_es, bow_pt),
    "MUSE (baseline)": castro_features(data, emb_es, emb_pt),
    "LaBSE palavra": castro_features(data, labse_es, labse_pt),
    "LaBSE palavra (vocab. da lista)": castro_features(data, iso_es, iso_pt),
    "LaBSE contexto": castro_features(data, ctx_es, ctx_pt),
}
feats["MUSE + LaBSE contexto"] = np.hstack([feats["MUSE (baseline)"], feats["LaBSE contexto"]])
feats["MUSE + BoW + PPMI"] = np.hstack([feats["MUSE (baseline)"], feats["BoW + PPMI"]])
feats["Todas + grafia"] = np.hstack([feats["MUSE (baseline)"], feats["BoW + PPMI"],
                                     feats["LaBSE contexto"], feats["LaBSE palavra"], grafia])

cos_mean = pd.DataFrame({name: 1 - feats[name][:, 0]
                         for name in ["BoW + PPMI", "MUSE (baseline)", "LaBSE palavra", "LaBSE contexto"]}).assign(
    classe=data.label.map(NAMES)).groupby("classe").mean().T.rename_axis("representação").reset_index()
save_table(cos_mean, "fase2_cosseno_medio")
cos_mean

# %% [markdown]
# ## 5. Validação cruzada de 5 folds

# %%
CLASSIFIERS = {
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "Regressão logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def run_cv(X, labels, clf):
    scores, pred = [], np.empty_like(labels)
    for tr, te in cv.split(X, labels):
        model = clone(clf).fit(X[tr], labels[tr])
        pred[te] = model.predict(X[te])
        scores.append(classification_metrics(labels[te], pred[te]))
    return pd.DataFrame(scores), pred


def cv_row(fname, cname, s, n):
    return {"features": fname, "classificador": cname, "n": n,
            "acurácia": s["acurácia"].mean(),
            "acurácia ±95%": 1.96 * s["acurácia"].std(ddof=0) / np.sqrt(len(s)),
            "F1 cognato": s["F1 cognato"].mean(), "F1 falso amigo": s["F1 falso amigo"].mean(),
            "F1 macro": s["F1 macro"].mean()}


rows, oof = [], {}
for fname, X in feats.items():
    for cname, clf in CLASSIFIERS.items():
        s, oof[fname, cname] = run_cv(X, y, clf)
        rows.append(cv_row(fname, cname, s, len(y)))
cv_table = pd.DataFrame(rows)
save_table(cv_table, "fase2_cv")
cv_table

# %% [markdown]
# ### Significância (McNemar exato, predições fora do fold, SVM)
# A = baseline MUSE; B = cada alternativa. p < 0,05 indica diferença real entre os dois classificadores.

# %%
base = oof["MUSE (baseline)", "SVM (RBF)"]
sig = pd.DataFrame([{"B": f, "acurácia A": (base == y).mean(), "acurácia B": (oof[f, "SVM (RBF)"] == y).mean(),
                     **mcnemar(y, base, oof[f, "SVM (RBF)"])} for f in feats if f != "MUSE (baseline)"])
save_table(sig, "fase2_mcnemar", floatfmt=".4f")
sig

# %% [markdown]
# ## 6. LaBSE na cobertura completa
# O LaBSE codifica qualquer palavra, então a variante isolada pode ser avaliada em todos os pares únicos,
# sem depender do MUSE nem do corpus.

# %%
y_all = pairs.label.to_numpy()
full_feats = {
    "Só grafia": np.array([[edit_similarity(a, b)] for a, b in zip(pairs.es, pairs.pt)]),
    "LaBSE palavra": castro_features(pairs, labse_es, labse_pt),
}
rows = []
for fname, X in full_feats.items():
    for cname, clf in CLASSIFIERS.items():
        s, _ = run_cv(X, y_all, clf)
        rows.append(cv_row(fname, cname, s, len(y_all)))
full_table = pd.DataFrame(rows)
save_table(full_table, "fase2_cv_cobertura_total")
full_table

# %% [markdown]
# ## 7. Split oficial treino/teste (subconjunto comum)

# %%
pos = {k: i for i, k in enumerate(zip(data.es, data.pt))}
tr_idx = sorted({pos[k] for k in zip(*load_pairs("train")[["es", "pt"]].T.values) if k in pos})
te_idx = sorted({pos[k] for k in zip(*load_pairs("test")[["es", "pt"]].T.values) if k in pos} - set(tr_idx))
print(f"treino: {len(tr_idx)} | teste: {len(te_idx)} (pares do subconjunto comum)")
rows = []
for fname, X in feats.items():
    for cname, clf in CLASSIFIERS.items():
        model = clone(clf).fit(X[tr_idx], y[tr_idx])
        rows.append({"features": fname, "classificador": cname,
                     **classification_metrics(y[te_idx], model.predict(X[te_idx]))})
split_table = pd.DataFrame(rows)
save_table(split_table, "fase2_split")
split_table

# %% [markdown]
# ## 8. Onde as representações discordam
# Pares em que o baseline MUSE e o BoW + PPMI ou o LaBSE com contexto discordam, com as palavras de
# contexto do BoW que ajudam a explicar a decisão.

# %%
diff = data[["es", "pt"]].assign(
    real=[NAMES[v] for v in y],
    MUSE=[NAMES[v] for v in oof["MUSE (baseline)", "SVM (RBF)"]],
    BoW=[NAMES[v] for v in oof["BoW + PPMI", "SVM (RBF)"]],
    LaBSE_ctx=[NAMES[v] for v in oof["LaBSE contexto", "SVM (RBF)"]],
)
diff["contextos ES"] = [top_contexts(bow_es[a], 6) for a in data.es]
diff["contextos PT"] = [top_contexts(bow_pt[b], 6) for b in data.pt]
disagree = diff[(diff.MUSE != diff.BoW) | (diff.MUSE != diff.LaBSE_ctx)]
disagree.to_csv(PROCESSED / "fase2_discordancias.csv", index=False)
print(f"pares com discordância: {len(disagree)} de {len(diff)}")
print("acertos por modelo nos pares com discordância:",
      {m: int((disagree[m] == disagree.real).sum()) for m in ["MUSE", "BoW", "LaBSE_ctx"]})
disagree.head(25)

# %% [markdown]
# ## 9. Salvar as features para a mineração (notebook 05)

# %%
out = data[["es", "pt", "label"]].copy()
for fname in ["BoW + PPMI", "MUSE (baseline)", "LaBSE palavra", "LaBSE contexto"]:
    for j, col in enumerate(["dist", "ordinal", "dist_vizinhos"]):
        out[f"{fname}|{col}"] = feats[fname][:, j]
out["grafia"] = grafia[:, 0]
out.to_csv(PROCESSED / "fase2_features.csv", index=False)
out.shape
