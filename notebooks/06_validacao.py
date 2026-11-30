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
# # 06 — Validação manual e análise de erros (Fase 2.3)
#
# 1. **Precisão da mineração:** a amostra cega de 100 pares (`results/validacao_manual.csv`), rotulada à
#    mão, é cruzada com a chave (`data/processed/validacao_chave.csv`) e com os candidatos ranqueados.
#    Duas precisões: **estrita** (só `falso amigo`) e **ampla** (`falso amigo` + `parcial`).
#    Intervalos de 95% de Wilson.
# 2. **Erros da mineração:** os cognatos que o classificador pôs no topo, com os contextos do BoW.
# 3. **Erros do classificador na lista anotada:** predições fora do fold do baseline MUSE (SVM, mesmos
#    folds do notebook 04), por frequência e por tipo de erro, explicadas com os contextos do BoW + PPMI.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ffcore import (PROCESSED, ROOT, SEED, TABLES, Corpus, bow_ppmi_space, load_muse_dictionary,
                    load_pairs, save_figure, save_table)

LABELS = ["falso amigo", "parcial", "cognato", "erro"]

labels = pd.read_csv(ROOT / "results" / "validacao_manual.csv")
key = pd.read_csv(PROCESSED / "validacao_chave.csv")
assert (labels.es.values == key.es.values).all() and (labels.pt.values == key.pt.values).all()
cand = pd.read_csv(TABLES / "mineracao_candidatos.csv")
val = (key.assign(rótulo=labels["rótulo_manual"].str.strip().str.lower())
       .merge(cand[["es", "pt", "grafia", "cos_muse", "tradução no dicionário", "freq_es", "freq_pt"]],
              on=["es", "pt"], how="left"))
val["grupo"] = np.where(val["grafia idêntica"], "grafia idêntica", "grafia diferente")
assert val.rótulo.isin(LABELS).all(), set(val.rótulo) - set(LABELS)
val.rótulo.value_counts()

# %% [markdown]
# ## 1. Precisão por grupo

# %%
def wilson(hits, n):
    ci = binomtest(int(hits), int(n)).proportion_ci(method="wilson")
    return ci.low, ci.high


def precision_rows(df, by):
    rows = []
    for name, g in df.groupby(by, sort=False):
        row = {by: name, "n": len(g)}
        for lab in LABELS:
            row[lab] = int((g.rótulo == lab).sum())
        for kind, hit in [("estrita", g.rótulo == "falso amigo"),
                          ("ampla", g.rótulo.isin(["falso amigo", "parcial"]))]:
            lo, hi = wilson(hit.sum(), len(g))
            row[f"precisão {kind}"] = hit.mean()
            row[f"IC95% {kind}"] = f"{lo:.2f}–{hi:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


prec = pd.concat([precision_rows(val, "grupo"),
                  precision_rows(val.assign(grupo="total"), "grupo")], ignore_index=True)
save_table(prec, "validacao_precisao", floatfmt=".2f")
prec

# %% [markdown]
# ### Precisão dentro do topo: os mais prováveis acertam mais?
# A amostra saiu dos 250 candidatos mais prováveis de cada grupo. Dividimos cada grupo pela mediana de
# P(falso amigo) da amostra, e separamos também os pares que o dicionário MUSE já dá como tradução.

# %%
val["metade"] = val.groupby("grupo").p_falso_amigo.transform(
    lambda p: np.where(p >= p.median(), "metade de cima", "metade de baixo"))
by_half = precision_rows(val.assign(faixa=val.grupo + " · " + val.metade), "faixa")
by_dic = precision_rows(val.assign(faixa=np.where(val["tradução no dicionário"], "no dicionário MUSE",
                                                  "fora do dicionário")), "faixa")
sub = pd.concat([by_half, by_dic], ignore_index=True)
save_table(sub, "validacao_precisao_subgrupos", floatfmt=".2f")
sub

# %% [markdown]
# ### Estimativa de falsos amigos novos no topo
# Precisão estrita × 250 candidatos de cada grupo, com o intervalo de Wilson.

# %%
est = []
for g in ["grafia idêntica", "grafia diferente"]:
    d = val[val.grupo == g]
    hits = (d.rótulo == "falso amigo").sum()
    lo, hi = wilson(hits, len(d))
    est.append({"grupo": g, "falsos amigos estimados no top 250": round(hits / len(d) * 250),
                "IC95%": f"{round(lo * 250)}–{round(hi * 250)}"})
est = pd.DataFrame(est)
save_table(est, "validacao_estimativa")
est

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))
groups = ["grafia idêntica", "grafia diferente", "total"]
colors = {"falso amigo": "#c0392b", "parcial": "#e59866", "cognato": "#5d8aa8", "erro": "#999999"}
left = np.zeros(len(groups))
for lab in LABELS:
    vals = np.array([((val.rótulo if g == "total" else val.rótulo[val.grupo == g]) == lab).mean()
                     for g in groups])
    ax.barh(groups, vals, left=left, color=colors[lab], label=lab)
    for i, v in enumerate(vals):
        if v >= 0.06:
            ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9)
    left += vals
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("fração da amostra validada (50 pares por grupo)")
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save_figure(fig, "validacao_rotulos")

# %% [markdown]
# ## 2. Erros da mineração
# Os pares rotulados `cognato` que o classificador colocou no topo, comparados com os falsos amigos
# confirmados: cosseno MUSE, grafia e frequência mínima do par.

# %%
val["freq_min"] = val[["freq_es", "freq_pt"]].min(axis=1)
profile = (val.groupby("rótulo")
           .agg(n=("es", "size"), cos_muse=("cos_muse", "median"), grafia=("grafia", "median"),
                freq_mediana=("freq_min", "median"), no_dicionario=("tradução no dicionário", "mean"))
           .reindex(LABELS).dropna(how="all").reset_index())
save_table(profile, "validacao_perfil_rotulos")
profile

# %%
errors_mined = (val[val.rótulo == "cognato"]
                .merge(labels[["es", "pt", "contextos ES (traduzidos)", "contextos PT"]], on=["es", "pt"])
                .sort_values("p_falso_amigo", ascending=False)
                [["es", "pt", "grupo", "p_falso_amigo", "cos_muse", "freq_es", "freq_pt",
                  "contextos ES (traduzidos)", "contextos PT"]])
save_table(errors_mined, "validacao_erros_mineracao")
errors_mined

# %% [markdown]
# ## 3. Erros do classificador na lista anotada
# Predições fora do fold do baseline MUSE (SVM RBF, os mesmos 5 folds com semente 42 do notebook 04)
# sobre os 584 pares do subconjunto comum.

# %%
feats = pd.read_csv(PROCESSED / "fase2_features.csv")
muse_cols = [c for c in feats.columns if c.startswith("MUSE (baseline)|")]
X, y = feats[muse_cols].to_numpy(), feats.label.to_numpy()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
pred = np.empty_like(y)
for tr, te in cv.split(X, y):
    pred[te] = clone(make_pipeline(StandardScaler(), SVC())).fit(X[tr], y[tr]).predict(X[te])
print(f"acurácia MUSE fora do fold: {(pred == y).mean():.3f}")

corpus_es, corpus_pt = Corpus.load("es"), Corpus.load("pt")
NAMES = {1: "cognato", 0: "falso amigo"}
res = feats[["es", "pt"]].assign(
    real=[NAMES[v] for v in y], MUSE=[NAMES[v] for v in pred],
    cos_muse=1 - feats["MUSE (baseline)|dist"], grafia=feats.grafia,
    freq_min=[min(corpus_es.count(a), corpus_pt.count(b)) for a, b in zip(feats.es, feats.pt)])
res["erro"] = np.select([res.real == res.MUSE, res.real == "falso amigo"],
                        ["acerto", "falso amigo → cognato"], "cognato → falso amigo")
res.erro.value_counts()

# %% [markdown]
# ### Erros por frequência
# Quartis da frequência mínima do par na amostra da Wikipedia.

# %%
res["quartil de frequência"] = pd.qcut(res.freq_min, 4, labels=["Q1 (raras)", "Q2", "Q3", "Q4 (frequentes)"])
by_freq = (res.groupby("quartil de frequência", observed=True)
           .agg(pares=("es", "size"), freq_de=("freq_min", "min"), freq_até=("freq_min", "max"),
                acurácia=("erro", lambda e: (e == "acerto").mean()))
           .reset_index())
save_table(by_freq, "fase2_erros_frequencia")
by_freq

# %%
by_type = (res.groupby("erro")
           .agg(pares=("es", "size"), cos_muse=("cos_muse", "median"), grafia=("grafia", "median"),
                freq_mediana=("freq_min", "median"))
           .reset_index())
save_table(by_type, "fase2_erros_tipo")
by_type

# %% [markdown]
# ### Os erros com as palavras de contexto do BoW + PPMI
# Mesmo espaço BoW do notebook 04 (mesmos alvos e dicionário sem os pares da lista). Para cada erro:
# o cosseno MUSE, o cosseno BoW e as palavras de contexto mais fortes de cada lado.

# %%
pairs = load_pairs("all")
dic = load_muse_dictionary("es", "pt")
dic = dic[~(dic.es.isin(set(pairs.es)) | dic.pt.isin(set(pairs.pt)))]
bow_es, bow_pt, bow_dims = bow_ppmi_space(
    corpus_es, corpus_pt, dic,
    list(dict.fromkeys(corpus_es.vocab[:10_000] + feats.es.tolist())),
    list(dict.fromkeys(corpus_pt.vocab[:10_000] + feats.pt.tolist())))


def top_contexts(vec, k=6):
    return ", ".join(bow_dims[i] for i in np.argsort(-vec)[:k] if vec[i] > 0)


res["cos_bow"] = [float(bow_es[a] @ bow_pt[b]) for a, b in zip(res.es, res.pt)]
errs = res[res.erro != "acerto"].copy()
errs["contextos ES (traduzidos)"] = [top_contexts(bow_es[a]) for a in errs.es]
errs["contextos PT"] = [top_contexts(bow_pt[b]) for b in errs.pt]
errs = errs.sort_values(["erro", "cos_muse"], ascending=[True, False])
ERR_COLS = ["es", "pt", "real", "MUSE", "cos_muse", "cos_bow", "grafia", "freq_min",
            "contextos ES (traduzidos)", "contextos PT"]
errs[ERR_COLS].to_csv(PROCESSED / "fase2_erros_muse.csv", index=False)
print(f"{len(errs)} erros salvos em data/processed/fase2_erros_muse.csv")

# %% [markdown]
# O cosseno BoW separa os erros? Mediana por classe real e resultado do MUSE.

# %%
bow_by = (res.groupby(["real", "erro"]).cos_bow.agg(pares="size", mediana="median").reset_index())
save_table(bow_by, "fase2_erros_cos_bow")
bow_by

# %% [markdown]
# Falsos amigos que o MUSE chamou de cognato (maior cosseno MUSE primeiro):

# %%
fn = errs[errs.erro == "falso amigo → cognato"]
save_table(fn.head(15)[ERR_COLS], "fase2_erros_fn")
fn.head(15)[ERR_COLS]

# %% [markdown]
# Cognatos que o MUSE chamou de falso amigo (menor cosseno MUSE primeiro):

# %%
fp = errs[errs.erro == "cognato → falso amigo"].sort_values("cos_muse")
save_table(fp.head(15)[ERR_COLS], "fase2_erros_fp")
fp.head(15)[ERR_COLS]
