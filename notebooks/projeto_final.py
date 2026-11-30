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
# # Parecidas, mas não iguais: falsos amigos espanhol–português
#
# **SCC0233 — Aplicações de Aprendizado de Máquina e Mineração de Dados (ICMC-USP)**
# · Paulo Sebastian Rojo Pinedo
#
# *Exquisito* (ES, "delicioso") e *esquisito* (PT, "estranho") são escritos quase igual, mas significam
# coisas diferentes: são **falsos amigos**. *Abierto* / *aberto* significam o mesmo: são **cognatos**.
#
# **Pergunta de pesquisa:** embeddings multilíngues de frase (LaBSE) detectam falsos amigos melhor que
# embeddings estáticos de palavra alinhados (MUSE), usados pelo baseline de Castro et al. (2018)?
#
# ## Fluxo do notebook
#
# ```
#  lista anotada (Sepúlveda & Aluísio, 2011) ──► features de Castro et al. por representação
#        584 pares cognato / falso amigo            (grafia · BoW+PPMI · MUSE · LaBSE palavra · LaBSE contexto)
#                                                              │
#                                                              ▼
#                                        validação cruzada 5 folds (SVM, regressão logística)
#                                                + teste de McNemar contra o baseline MUSE
#                                                              │
#  Wikipedia ES/PT (Leipzig, 1M frases) ──► pares de grafia parecida ──► classificador ──► ranking
#                                                                                           │
#                                                     validação manual cega de 100 pares ◄──┘
# ```
#
# ## Como executar
#
# | Modo | O que faz | Requisitos | Tempo |
# |---|---|---|---|
# | `"rapido"` (padrão) | Usa as features e os candidatos já calculados em `data/projeto/` (1,8 MB, no repositório) e refaz toda a avaliação, figuras e tabelas | `pip install -r requirements.txt` (pandas, scikit-learn, scipy, matplotlib) | < 1 min, qualquer laptop ou Colab |
# | `"completo"` | Baixa os dados brutos (~1,5 GB), recalcula embeddings e features do zero executando os notebooks 01–07, atualiza `data/projeto/` e depois segue este notebook | `pip install -r requirements-completo.txt`, ~7 GB de disco | ~1 h em CPU |
#
# A semente é fixa (42): o modo rápido reproduz exatamente os números do relatório. A seção 7
# confere isso com `assert`.

# %%
MODO = "rapido"  # "rapido" ou "completo"

# %% [markdown]
# ## 0. Preparação do ambiente
# Localiza a raiz do repositório. No Google Colab (ou fora do repositório), clona o repositório.

# %%
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/PauloRPinedo/falsos-amigos-es-pt.git"


def find_root() -> Path:
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "data" / "projeto" / "features.csv").exists():
            return p
    target = Path.cwd() / "falsos-amigos-es-pt"
    if not target.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(target)], check=True)
    return target


ROOT = find_root()
DATA = ROOT / "data" / "projeto"
TABLES = ROOT / "results" / "tables"
print("raiz do projeto:", ROOT.name)

if MODO == "completo":
    # Recalcula tudo a partir dos dados brutos e atualiza data/projeto/ (ver src/reproduzir_tudo.py).
    subprocess.run([sys.executable, str(ROOT / "src" / "reproduzir_tudo.py")], check=True)

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
NAMES = {1: "cognato", 0: "falso amigo"}
pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 80)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 1. Dados
#
# **Lista anotada** de Sepúlveda Torres & Aluísio (2011), distribuída por Castro et al. (2018):
# pares ES–PT de grafia parecida rotulados como cognato, falso amigo ou só tradução (descartados aqui).
# Os 39 pares marcados como **parciais** são falsos amigos em parte dos sentidos (ex.: *copa*).

# %%
pairs = pd.read_csv(DATA / "pares_rotulados.csv", keep_default_na=False)
pd.crosstab(pairs.split, pairs.classe, margins=True, margins_name="total")

# %%
pairs[pairs.label != -1].groupby("classe").sample(4, random_state=SEED)[["es", "pt", "classe", "parcial"]]

# %% [markdown]
# Usamos os **584 pares** cognato/falso amigo em que todas as representações têm vetor para as duas
# palavras (subconjunto comum), para que as comparações sejam justas.

# %%
feats_df = pd.read_csv(DATA / "features.csv", keep_default_na=False)
y = feats_df.label.to_numpy()
MAJ = max(y.mean(), 1 - y.mean())
print(f"{len(feats_df)} pares · cognatos: {(y == 1).sum()} · falsos amigos: {(y == 0).sum()} "
      f"· classe majoritária: {MAJ:.1%}")
feats_df.head()

# %% [markdown]
# ## 2. Representações e features
#
# Cada par é descrito pelas **3 features de Castro et al. (2018)**, calculadas em cada espaço vetorial:
#
# 1. `dist`: distância de cosseno entre o vetor ES e o vetor PT;
# 2. `ordinal`: quantas palavras PT estão mais perto de v_pt do que v_es (posição no ranking);
# 3. `dist_vizinhos`: soma das distâncias de v_pt aos 5 vizinhos mais próximos de v_es.
#
# | Representação | Como o vetor da palavra é obtido |
# |---|---|
# | **Só grafia** | 1 feature: similaridade de edição (1 − Levenshtein normalizado) |
# | **BoW + PPMI** | Contagem de contextos (janela ±5) na Wikipedia, ponderada por PPMI; contextos ES traduzidos para PT pelo dicionário MUSE |
# | **MUSE** (baseline) | Embeddings fastText alinhados ES–PT (300 d) |
# | **LaBSE palavra** | LaBSE (768 d) aplicado à palavra isolada |
# | **LaBSE contexto** | Média do LaBSE de até 16 frases da Wikipedia que contêm a palavra |
#
# O cálculo (que exige os embeddings e o corpus) está em `src/ffcore.py` e nos notebooks 02 e 04;
# aqui lemos o resultado.

# %%
REPS = ["BoW + PPMI", "MUSE (baseline)", "LaBSE palavra", "LaBSE contexto"]
F = {"Só grafia": feats_df[["grafia"]].to_numpy()}
for rep in REPS:
    F[rep] = feats_df[[f"{rep}|dist", f"{rep}|ordinal", f"{rep}|dist_vizinhos"]].to_numpy()
F["MUSE + LaBSE contexto"] = np.hstack([F["MUSE (baseline)"], F["LaBSE contexto"]])
F["MUSE + BoW + PPMI"] = np.hstack([F["MUSE (baseline)"], F["BoW + PPMI"]])
F["Todas + grafia"] = np.hstack([F["MUSE (baseline)"], F["BoW + PPMI"], F["LaBSE contexto"],
                                 F["LaBSE palavra"], F["Só grafia"]])
pd.Series({k: v.shape[1] for k, v in F.items()}, name="nº de features")

# %% [markdown]
# ### Por que o LaBSE deveria (ou não) ajudar?
# Cosseno médio ES–PT por classe. Um bom detector precisa de **distância grande entre as barras**:
# cognatos perto, falsos amigos longe.

# %%
cos = pd.DataFrame({rep: 1 - F[rep][:, 0] for rep in REPS}).assign(classe=feats_df.label.map(NAMES))
cos = cos.groupby("classe").mean().T
cos["diferença"] = cos["cognato"] - cos["falso amigo"]
cos

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))
x = np.arange(len(cos))
ax.bar(x - 0.2, cos["cognato"], 0.4, color="#5d8aa8", label="cognato")
ax.bar(x + 0.2, cos["falso amigo"], 0.4, color="#c0392b", label="falso amigo")
ax.set_xticks(x, cos.index)
ax.set_ylabel("cosseno médio ES–PT")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# O LaBSE põe quase todos os pares perto de 1: a diferença entre as classes cai de 0,26 (MUSE) para
# 0,06–0,07. O LaBSE foi treinado para que **traduções** fiquem juntas, e um falso amigo de grafia
# idêntica tende a ser tratado como "a mesma palavra".

# %% [markdown]
# ## 3. Classificação: validação cruzada de 5 folds
#
# - Classificadores: SVM com kernel RBF (como Castro et al.) e regressão logística, ambos com
#   padronização das features.
# - `StratifiedKFold(5, shuffle=True, random_state=42)`: os mesmos folds para todas as representações.
# - Métricas: acurácia (média dos folds, ±95% = 1,96·dp/√5) e F1 por classe.

# %%
CLASSIFIERS = {
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "Regressão logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def metrics(y_true, y_pred):
    return {"acurácia": accuracy_score(y_true, y_pred),
            "F1 cognato": f1_score(y_true, y_pred, pos_label=1),
            "F1 falso amigo": f1_score(y_true, y_pred, pos_label=0),
            "F1 macro": f1_score(y_true, y_pred, average="macro")}


def run_cv(X, clf):
    scores, pred = [], np.empty_like(y)
    for tr, te in cv.split(X, y):
        pred[te] = clone(clf).fit(X[tr], y[tr]).predict(X[te])
        scores.append(metrics(y[te], pred[te]))
    s = pd.DataFrame(scores)
    return {"acurácia": s["acurácia"].mean(),
            "acurácia ±95%": 1.96 * s["acurácia"].std(ddof=0) / np.sqrt(len(s)),
            **s.drop(columns="acurácia").mean().to_dict()}, pred


rows, oof = [], {}
for fname, X in F.items():
    for cname, clf in CLASSIFIERS.items():
        res, oof[fname, cname] = run_cv(X, clf)
        rows.append({"features": fname, "classificador": cname, **res})
cv_table = pd.DataFrame(rows)
cv_table.set_index(["features", "classificador"])

# %%
svm = cv_table[cv_table.classificador == "SVM (RBF)"].set_index("features").loc[list(F)]
colors = ["#999999", "#5d8aa8", "#c0392b", "#e59866", "#e59866", "#d98880", "#d98880", "#d98880"]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(svm.index, svm["acurácia"], xerr=svm["acurácia ±95%"], color=colors, capsize=3)
for i, (v, e) in enumerate(zip(svm["acurácia"], svm["acurácia ±95%"])):
    ax.text(v + e + 0.012, i, f"{v:.1%}", va="center", fontsize=9)
ax.axvline(MAJ, color="#555555", lw=0.8, ls="--")
ax.text(MAJ + 0.004, len(svm) - 0.4, f"classe majoritária ({MAJ:.1%})", fontsize=8, color="#555555")
ax.invert_yaxis()
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("acurácia SVM (5 folds, ±95%)")
plt.show()

# %% [markdown]
# ### Significância: teste de McNemar exato
# Compara as predições fora do fold do baseline MUSE (A) com cada alternativa (B), nos mesmos 584
# exemplos. p < 0,05 indica que a diferença não é acaso.

# %%
def mcnemar(pred_a, pred_b):
    only_a = int(((pred_a == y) & (pred_b != y)).sum())
    only_b = int(((pred_a != y) & (pred_b == y)).sum())
    n = only_a + only_b
    return {"só A acerta": only_a, "só B acerta": only_b,
            "p-valor": binomtest(min(only_a, only_b), n, 0.5).pvalue if n else 1.0}


base = oof["MUSE (baseline)", "SVM (RBF)"]
sig = pd.DataFrame([{"B": f, "acurácia A (MUSE)": (base == y).mean(),
                     "acurácia B": (oof[f, "SVM (RBF)"] == y).mean(), **mcnemar(base, oof[f, "SVM (RBF)"])}
                    for f in F if f != "MUSE (baseline)"])
sig.round({"acurácia A (MUSE)": 3, "acurácia B": 3, "p-valor": 4})

# %% [markdown]
# **Resposta à pergunta: não.** O LaBSE (palavra 69,0%, contexto 71,2%) fica bem abaixo do MUSE
# (82,9%), com p < 0,0001. Combinar todas as representações dá 84,3%, mas a diferença para o MUSE sozinho
# não é significativa (p = 0,30). Para comparação: Castro et al. (2018) relatam 77,28% com word2vec
# treinado na Wikipedia; nosso baseline com MUSE supera esse valor.

# %% [markdown]
# ## 4. Mineração de falsos amigos novos na Wikipedia
#
# 1. Vocabulário: as 30 mil palavras mais frequentes de cada língua (Leipzig, Wikipedia 2021, 1M frases).
# 2. Pares de grafia parecida: similaridade de edição ≥ 0,8 → 41.527 pares.
# 3. Classificador: regressão logística com as features MUSE + grafia, treinada nos 636 pares anotados
#    cobertos pelo MUSE (os pares da lista são excluídos dos candidatos).
# 4. Um candidato por palavra ES e por palavra PT, sem nomes próprios → **11.605 candidatos**,
#    ordenados por P(falso amigo).
#
# O cálculo está no notebook `05_mineracao`; aqui lemos a lista ranqueada.

# %%
cand = pd.read_csv(DATA / "candidatos_mineracao.csv", keep_default_na=False)
cand["grafia idêntica"] = cand["grafia idêntica"].astype(str) == "True"
print(f"{len(cand)} candidatos")
FAIXAS = ["muito provável (≥0,9)", "provável (0,7–0,9)", "incerto (0,5–0,7)", "cognato provável (<0,5)"]
pd.crosstab(cand.faixa, cand["grafia idêntica"].map({True: "grafia idêntica", False: "grafia diferente"})).loc[FAIXAS]

# %%
COLS = ["es", "pt", "p_falso_amigo", "cos_muse", "grafia"]
print("Top 10, grafia idêntica:")
display(cand[cand["grafia idêntica"]].head(10)[COLS].reset_index(drop=True))
print("Top 10, grafia diferente:")
display(cand[~cand["grafia idêntica"]].head(10)[COLS].reset_index(drop=True))

# %% [markdown]
# ## 5. Validação manual cega
#
# Sorteamos 50 pares entre os 250 mais prováveis de cada grupo (grafia idêntica e diferente) e
# rotulamos à mão **sem ver a probabilidade**: falso amigo, parcial, cognato ou erro (ex.: nome próprio).
# Precisão **estrita** = só falso amigo; **ampla** = falso amigo + parcial. Intervalos de 95% de Wilson.

# %%
LABELS = ["falso amigo", "parcial", "cognato", "erro"]
labels = pd.read_csv(DATA / "validacao_manual.csv", keep_default_na=False)
key = pd.read_csv(DATA / "validacao_chave.csv", keep_default_na=False)
assert (labels.es.values == key.es.values).all() and (labels.pt.values == key.pt.values).all()
val = key.assign(rótulo=labels["rótulo_manual"].str.strip().str.lower())
val["grupo"] = np.where(val["grafia idêntica"].astype(str) == "True", "grafia idêntica", "grafia diferente")
assert val.rótulo.isin(LABELS).all()


def wilson(hits, n):
    ci = binomtest(int(hits), int(n)).proportion_ci(method="wilson")
    return f"{ci.low:.2f}–{ci.high:.2f}"


def precision_rows(df):
    rows = []
    for name, g in df.groupby("grupo", sort=False):
        strict, broad = g.rótulo == "falso amigo", g.rótulo.isin(["falso amigo", "parcial"])
        rows.append({"grupo": name, "n": len(g), **{lab: int((g.rótulo == lab).sum()) for lab in LABELS},
                     "precisão estrita": strict.mean(), "IC95% estrita": wilson(strict.sum(), len(g)),
                     "precisão ampla": broad.mean(), "IC95% ampla": wilson(broad.sum(), len(g))})
    return pd.DataFrame(rows)


prec = pd.concat([precision_rows(val), precision_rows(val.assign(grupo="total"))], ignore_index=True)
prec

# %%
est = prec[prec.grupo != "total"][["grupo", "precisão estrita"]].copy()
est["falsos amigos estimados no top 250"] = (est["precisão estrita"] * 250).round().astype(int)
est

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.6))
lab_colors = {"falso amigo": "#c0392b", "parcial": "#e59866", "cognato": "#5d8aa8", "erro": "#999999"}
p = prec.set_index("grupo")
left = np.zeros(len(p))
for lab in LABELS:
    share = p[lab] / p["n"]
    ax.barh(p.index, share, left=left, color=lab_colors[lab], label=lab)
    left += share
ax.invert_yaxis()
ax.set_xlabel("proporção da amostra")
ax.legend(ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02), loc="lower center")
plt.show()

# %% [markdown]
# Com grafia **diferente**, 94% dos candidatos do topo são falsos amigos (*rienda* "rédea" / *renda*,
# *costas* "litoral" / *contas*). Com grafia **idêntica** a precisão cai para 44%: muitos são cognatos
# usados em temas diferentes em cada Wikipedia. Estimativa: ~110 + ~235 falsos amigos novos entre os 500
# primeiros candidatos.

# %% [markdown]
# ## 6. Análise de erros do baseline MUSE
# Predições fora do fold do SVM com MUSE na lista anotada.

# %%
err = feats_df[["es", "pt"]].assign(real=pd.Series(y).map(NAMES), MUSE=pd.Series(base).map(NAMES))
err = err[err.real != err.MUSE].merge(pairs[["es", "pt", "parcial"]].drop_duplicates(["es", "pt"]),
                                      on=["es", "pt"], how="left")
print(f"erros: {len(err)} de {len(y)}")
err.groupby(["real", "MUSE"]).parcial.agg(["count", "sum"]).rename(
    columns={"count": "erros", "sum": "marcados como parciais na lista"})

# %%
ctx = pd.read_csv(DATA / "erros_muse.csv", keep_default_na=False)
ctx[["es", "pt", "real", "MUSE", "cos_muse", "contextos ES (traduzidos)", "contextos PT"]].head(12)

# %% [markdown]
# Principais causas (detalhes no relatório):
# - **Falsos amigos parciais** na lista (*guitarra*, *copa*, *reforma*): o sentido principal é o mesmo nas
#   duas línguas, então nenhum vetor distribucional os separa dos cognatos.
# - **Locuções**: *embargo* aparece quase sempre em "sin embargo"; *pese*, *detrás*.
# - **Domínio da Wikipedia**: *partidas* (xadrez em ES × futebol em PT).
# - A frequência da palavra não explica os erros (acurácia por quartil: 81%, 89%, 78%, 84%).

# %% [markdown]
# ## 7. Verificação de reprodutibilidade
# Os números recalculados acima devem ser iguais aos do relatório (`results/tables/`).

# %%
ref = pd.read_csv(TABLES / "fase2_cv.csv").set_index(["features", "classificador"])
now = cv_table.set_index(["features", "classificador"])
common = now.index.intersection(ref.index)
assert len(common) == len(now)
assert np.allclose(now.loc[common, "acurácia"], ref.loc[common, "acurácia"])

ref_sig = pd.read_csv(TABLES / "fase2_mcnemar.csv").set_index("B")
cols = ["só A acerta", "só B acerta"]
assert (sig.set_index("B")[cols] == ref_sig.loc[sig.B, cols]).all().all()

ref_prec = pd.read_csv(TABLES / "validacao_precisao.csv").set_index("grupo")
assert np.allclose(prec.set_index("grupo").loc[ref_prec.index, "precisão estrita"], ref_prec["precisão estrita"])
print(f"OK: {len(common)} acurácias, {len(sig)} testes de McNemar e a precisão da validação conferem com o relatório.")

# %% [markdown]
# ## 8. Conclusões
#
# 1. **O baseline MUSE é forte:** 82,9% de acurácia, acima dos 77,28% de Castro et al. (2018).
# 2. **O LaBSE não ajuda a detectar falsos amigos** (69–71%, p < 0,0001): ele aproxima traduções e
#    comprime a diferença de cosseno entre as classes.
# 3. **O BoW + PPMI é pior (68,2%), mas explica as decisões** pelas palavras de contexto.
# 4. **Mineração útil:** 11.605 candidatos; precisão de 94% (grafia diferente) e 44% (grafia idêntica)
#    no topo do ranking.
# 5. **Limite:** os falsos amigos parciais da lista anotada parecem fixar o teto de ~84%; tratá-los como
#    uma terceira classe é o próximo passo.
#
# Referências: Sepúlveda Torres & Aluísio (2011); Castro, Bonanata & Rosá (2018); Conneau et al. (2018,
# MUSE); Feng et al. (2022, LaBSE); Goldhahn et al. (2012, Leipzig). Lista completa em
# `docs/relatorio_curto.pdf`.
