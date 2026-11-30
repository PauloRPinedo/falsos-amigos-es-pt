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
# # 02 — Baseline de Castro et al. (2018) (Fase 1.3)
#
# Reimplementação em Python atual do método de Castro, Bonanata & Rosá (2018):
#
# - **Features** (direção ES→PT): (1) distância de cosseno entre T(v_es) e v_pt; (2) número de
#   vetores PT mais próximos de v_pt do que T(v_es); (3) soma das distâncias entre v_pt e T(v) para os
#   5 vizinhos ES mais próximos de v_es.
# - **Classificador:** StandardScaler + SVM (RBF), como no código original; também regressão logística.
# - **Protocolo:** validação cruzada estratificada de 5 folds (como no artigo) e o split oficial
#   treino/teste do repositório.
#
# Diferença em relação ao original: em vez de word2vec treinado na Wikipedia, usamos os vetores
# fastText **já alinhados** do MUSE (Conneau et al., 2018). Testamos T = identidade (espaço já
# alinhado) e T aprendida por mínimos quadrados com o léxico `translations.txt`, como em Castro et al.
#
# Referência do artigo (validação cruzada de 5 folds): acurácia **77,28%** com cobertura de 97,91%
# (79,42% com a feature de frequência).

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ffcore import (PROCESSED, SEED, Embeddings, castro_features, classification_metrics,
                    edit_similarity, learn_linear_map, load_pairs, load_translations, save_table)

# %% [markdown]
# ## 1. Dados e cobertura

# %%
emb_es = Embeddings.load_muse("es")
emb_pt = Embeddings.load_muse("pt")

pairs = load_pairs("all").drop_duplicates(["es", "pt"]).reset_index(drop=True)
covered = pairs.es.isin(emb_es.index) & pairs.pt.isin(emb_pt.index)
data = pairs[covered].reset_index(drop=True)
print(f"pares únicos: {len(pairs)} | cobertos pelo MUSE: {len(data)} ({covered.mean():.2%})")
print(data.label.value_counts().rename({1: "cognato", 0: "falso amigo"}).to_dict())

# %% [markdown]
# ## 2. Transformação linear (Mikolov et al., 2013)
# Aprendida com `translations.txt`, retirando todo par cuja palavra ES ou PT esteja na lista de
# Sepúlveda (evita vazamento de informação para a avaliação).

# %%
lexicon = load_translations()
leak = lexicon.es.isin(set(pairs.es)) | lexicon.pt.isin(set(pairs.pt))
T, n_lex = learn_linear_map(emb_es, emb_pt, lexicon[~leak])
print(f"léxico: {len(lexicon)} pares | retirados por vazamento: {leak.sum()} | usados (no vocabulário): {n_lex}")

# %% [markdown]
# ## 3. Features

# %%
feats = {
    "Castro (MUSE, T = I)": castro_features(data, emb_es, emb_pt, T=None),
    "Castro (MUSE, T lstsq)": castro_features(data, emb_es, emb_pt, T=T),
}
sim_edicao = np.array([[edit_similarity(a, b)] for a, b in zip(data.es, data.pt)])
feats["Só grafia (similaridade de edição)"] = sim_edicao
feats["Castro (MUSE, T = I) + grafia"] = np.hstack([feats["Castro (MUSE, T = I)"], sim_edicao])
y = data.label.to_numpy()

PROCESSED.mkdir(parents=True, exist_ok=True)
pd.concat([data, pd.DataFrame(feats["Castro (MUSE, T = I)"], columns=["dist", "ordinal", "dist_vizinhos"]),
           pd.DataFrame(sim_edicao, columns=["sim_edicao"])], axis=1).to_csv(
    PROCESSED / "baseline_features.csv", index=False)

pd.DataFrame(feats["Castro (MUSE, T = I)"], columns=["dist", "ordinal", "dist_vizinhos"]).assign(
    classe=data.label.map({1: "cognato", 0: "falso amigo"})).groupby("classe").mean()

# %% [markdown]
# ## 4. Validação cruzada de 5 folds (protocolo do artigo)
# Média ± intervalo de 95% (1,96 · desvio / √5), como no código original.

# %%
CLASSIFIERS = {
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "Regressão logística": make_pipeline(StandardScaler(), LogisticRegression()),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def run_cv(X, clf):
    scores = []
    for tr, te in cv.split(X, y):
        model = clone(clf).fit(X[tr], y[tr])
        scores.append(classification_metrics(y[te], model.predict(X[te])))
    return pd.DataFrame(scores)


rows = []
majority = run_cv(np.zeros((len(y), 1)), DummyClassifier(strategy="most_frequent"))
rows.append({"features": "Classe majoritária", "classificador": "—",
             **{m: majority[m].mean() for m in majority}})
for fname, X in feats.items():
    for cname, clf in CLASSIFIERS.items():
        s = run_cv(X, clf)
        row = {"features": fname, "classificador": cname}
        for m in s:
            row[m] = s[m].mean()
            row[f"{m} ±95%"] = 1.96 * s[m].std(ddof=0) / np.sqrt(len(s))
        rows.append(row)
cv_table = pd.DataFrame(rows)
cols = ["features", "classificador", "acurácia", "acurácia ±95%", "F1 cognato", "F1 falso amigo", "F1 macro"]
cv_table = cv_table[cols]
cv_table.insert(2, "cobertura", covered.mean())
save_table(cv_table, "baseline_cv")
cv_table

# %% [markdown]
# ## 5. Split oficial treino/teste
# Arquivos `sepulveda2011_training.txt` e `sepulveda2011_testing.txt`, só os pares cobertos.

# %%
train = load_pairs("train")
test = load_pairs("test")
in_vocab = lambda d: d[d.es.isin(emb_es.index) & d.pt.isin(emb_pt.index)].reset_index(drop=True)
train_c, test_c = in_vocab(train), in_vocab(test)
print(f"treino: {len(train_c)}/{len(train)} cobertos | teste: {len(test_c)}/{len(test)} cobertos")


def split_features(d, fname):
    base = castro_features(d, emb_es, emb_pt, T=T if "lstsq" in fname else None)
    edit = np.array([[edit_similarity(a, b)] for a, b in zip(d.es, d.pt)])
    if fname.startswith("Só grafia"):
        return edit
    return np.hstack([base, edit]) if fname.endswith("+ grafia") else base


rows = []
for fname in feats:
    X_tr, X_te = split_features(train_c, fname), split_features(test_c, fname)
    for cname, clf in CLASSIFIERS.items():
        model = clone(clf).fit(X_tr, train_c.label)
        rows.append({"features": fname, "classificador": cname,
                     **classification_metrics(test_c.label, model.predict(X_te))})
split_table = pd.DataFrame(rows)
save_table(split_table, "baseline_split")
split_table

# %% [markdown]
# ## 6. Erros do melhor baseline (validação cruzada, SVM, T = I)

# %%
X = feats["Castro (MUSE, T = I)"]
pred = np.empty_like(y)
for tr, te in cv.split(X, y):
    pred[te] = clone(CLASSIFIERS["SVM (RBF)"]).fit(X[tr], y[tr]).predict(X[te])
errors = data.assign(previsto=pred)[pred != y]
errors = errors.assign(real=errors.label.map({1: "cognato", 0: "falso amigo"}))
errors[["es", "pt", "real"]].to_csv(PROCESSED / "baseline_erros.csv", index=False)
print(f"erros: {len(errors)} de {len(y)}")
print(errors.groupby("real").size().to_dict())
errors[["es", "pt", "real"]].head(20)
