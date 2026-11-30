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
# # 07 — Figuras do relatório (Fase 2.4)
#
# Só lê as tabelas já salvas pelos notebooks 04 e 06; não recalcula nada.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import pandas as pd

from ffcore import TABLES, save_figure

# %% [markdown]
# ## Acurácia por representação (validação cruzada, 584 pares, SVM)

# %%
cv = pd.read_csv(TABLES / "fase2_cv.csv")
cv = cv[cv.classificador == "SVM (RBF)"].set_index("features")
order = ["Só grafia", "BoW + PPMI", "LaBSE palavra", "LaBSE contexto", "MUSE (baseline)",
         "MUSE + LaBSE contexto", "MUSE + BoW + PPMI", "Todas + grafia"]
cv = cv.loc[order].reset_index()
colors = ["#999999", "#5d8aa8", "#e59866", "#e59866", "#c0392b", "#d98880", "#d98880", "#d98880"]

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(cv.features, cv["acurácia"], xerr=cv["acurácia ±95%"], color=colors, capsize=3)
for i, (v, e) in enumerate(zip(cv["acurácia"], cv["acurácia ±95%"])):
    ax.text(v + e + 0.012, i, f"{v:.1%}".replace(".", ","), va="center", fontsize=9)
ax.axvline(0.521, color="#555555", lw=0.8, ls="--")
ax.text(0.525, len(cv) - 0.4, "classe majoritária (52,1%)", fontsize=8, color="#555555")
ax.invert_yaxis()
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("acurácia (5 folds, ±95%)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save_figure(fig, "fase2_acuracia")

# %% [markdown]
# ## Cosseno médio ES–PT por classe

# %%
cos = pd.read_csv(TABLES / "fase2_cosseno_medio.csv")
fig, ax = plt.subplots(figsize=(6, 3.2))
x = list(range(len(cos)))
ax.bar([i - 0.2 for i in x], cos["cognato"], width=0.4, color="#5d8aa8", label="cognato")
ax.bar([i + 0.2 for i in x], cos["falso amigo"], width=0.4, color="#c0392b", label="falso amigo")
ax.set_xticks(x, cos["representação"])
ax.set_ylabel("cosseno médio ES–PT")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save_figure(fig, "fase2_cosseno")
