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
# # 01 — Análise exploratória (Fase 1.2)
#
# Lista anotada de Sepúlveda & Aluísio (2011), distribuída no repositório de Castro et al. (2018).
# Objetivos: distribuição dos rótulos, qualidade dos splits, cobertura no vocabulário MUSE e
# quanto a grafia e o significado separam cognatos de falsos amigos.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ffcore import (LABEL_NAMES, Embeddings, edit_similarity, load_pairs, save_figure,
                    save_table)

sns.set_theme(style="whitegrid")
PALETTE = {"cognato": "#2E6DA4", "falso amigo": "#D9622B"}

# %% [markdown]
# ## 1. Rótulos e splits

# %%
rows = []
for split in ["all", "train", "test"]:
    df = load_pairs(split, binary=False)
    counts = df.label.map(LABEL_NAMES).value_counts()
    rows.append({"split": split, "pares": len(df), **counts.to_dict()})
labels_table = pd.DataFrame(rows)[["split", "pares", "cognato", "falso amigo", "só tradução"]]
save_table(labels_table, "eda_rotulos", floatfmt=".0f")
labels_table

# %%
pairs = load_pairs("all")
train, test = load_pairs("train"), load_pairs("test")
key = lambda d: set(zip(d.es, d.pt))
dups = pairs[pairs.duplicated(["es", "pt"], keep=False)].sort_values("es")
print(f"pares binários: {len(pairs)} | duplicados: {pairs.duplicated(['es', 'pt']).sum()}")
print(f"treino: {len(train)} | teste: {len(test)} | interseção treino∩teste: {len(key(train) & key(test))}")
dups

# %% [markdown]
# ## 2. Grafia: similaridade de edição
#
# `edit_similarity` = 1 − distância de Levenshtein normalizada (1 = grafia idêntica).

# %%
pairs["classe"] = pairs.label.map(LABEL_NAMES)
pairs["sim_edicao"] = [edit_similarity(a, b) for a, b in zip(pairs.es, pairs.pt)]
pairs["identica"] = pairs.es == pairs.pt
grafia = (pairs.groupby("classe")
          .agg(pares=("es", "size"), sim_edicao_media=("sim_edicao", "mean"),
               grafia_identica=("identica", "mean"))
          .reset_index())
save_table(grafia, "eda_grafia")
grafia

# %%
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(pairs, x="sim_edicao", hue="classe", bins=20, palette=PALETTE,
             multiple="dodge", shrink=0.85, ax=ax)
ax.set(xlabel="similaridade de edição (1 = idêntica)", ylabel="pares",
       title="Similaridade de grafia por classe")
save_figure(fig, "eda_sim_edicao")

# %% [markdown]
# ## 3. Cobertura no vocabulário MUSE (200 mil palavras por língua)

# %%
emb_es = Embeddings.load_muse("es")
emb_pt = Embeddings.load_muse("pt")
pairs["in_es"] = pairs.es.isin(emb_es.index)
pairs["in_pt"] = pairs.pt.isin(emb_pt.index)
pairs["coberto"] = pairs.in_es & pairs.in_pt
cobertura = (pairs.groupby("classe")[["in_es", "in_pt", "coberto"]].mean().reset_index()
             .rename(columns={"in_es": "ES no vocab", "in_pt": "PT no vocab", "coberto": "par coberto"}))
save_table(cobertura, "eda_cobertura")
print(f"pares cobertos: {pairs.coberto.sum()} de {len(pairs)} ({pairs.coberto.mean():.1%})")
print("fora do vocabulário:", pairs.loc[~pairs.coberto, ["es", "pt", "classe"]].values.tolist())
cobertura

# %% [markdown]
# ## 4. Significado: cosseno entre os vetores MUSE alinhados

# %%
cov = pairs[pairs.coberto].copy()
cov["cos_muse"] = np.sum(emb_es[cov.es.tolist()] * emb_pt[cov.pt.tolist()], axis=1)
sentido = cov.groupby("classe").cos_muse.describe()[["mean", "50%", "std"]].reset_index()
save_table(sentido, "eda_cos_muse")
sentido

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.kdeplot(cov, x="cos_muse", hue="classe", fill=True, common_norm=False, palette=PALETTE, ax=axes[0])
axes[0].set(xlabel="cosseno MUSE (ES, PT)", title="Cosseno MUSE por classe")
sns.scatterplot(cov, x="sim_edicao", y="cos_muse", hue="classe", palette=PALETTE, s=18,
                alpha=0.7, ax=axes[1])
axes[1].set(xlabel="similaridade de edição", ylabel="cosseno MUSE", title="Grafia × significado")
save_figure(fig, "eda_cos_muse")

# %% [markdown]
# ## 5. Exemplos extremos
# Falsos amigos com cosseno alto e cognatos com cosseno baixo: casos difíceis para o classificador.

# %%
cols = ["es", "pt", "classe", "sim_edicao", "cos_muse"]
print("Falsos amigos mais 'parecidos' no espaço MUSE:")
print(cov[cov.label == 0].nlargest(8, "cos_muse")[cols].to_string(index=False))
print("\nCognatos mais 'distantes' no espaço MUSE:")
print(cov[cov.label == 1].nsmallest(8, "cos_muse")[cols].to_string(index=False))
