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
# # 03 — Avaliação da recuperação: MUSE × LaBSE (Fase 1.4)
#
# Duas tarefas de recuperação cross-lingual, medidas com P@1 e P@5 (acerto se a tradução correta
# está entre os k primeiros):
#
# 1. **Palavras (ES→PT)** com o dicionário bilíngue MUSE: para cada palavra ES, buscar a tradução
#    entre as 50 mil palavras PT mais frequentes.
# 2. **Frases (PT↔ES)** com o Tatoeba: para cada frase, buscar sua tradução entre 2.000 frases.
#
# MUSE usa os vetores fastText alinhados (frase = média dos vetores das palavras). LaBSE codifica a
# palavra isolada ou a frase inteira.

# %%
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from ffcore import (PROCESSED, SEED, Embeddings, load_muse_dictionary, load_tatoeba, normalize,
                    save_table)

N_CANDIDATES = 50_000
N_WORD_QUERIES = 1_500
N_SENTENCES = 2_000
rng = np.random.default_rng(SEED)

emb_es = Embeddings.load_muse("es")
emb_pt = Embeddings.load_muse("pt")
labse = SentenceTransformer("sentence-transformers/LaBSE", device="cpu")


def encode(texts, cache=None):
    """LaBSE normalizado, com cache em data/processed/ para os conjuntos grandes."""
    path = PROCESSED / f"{cache}.npy" if cache else None
    if path and path.exists():
        return np.load(path)
    vecs = labse.encode(list(texts), batch_size=256, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    if path:
        np.save(path, vecs)
    return vecs


def precision_at_k(ranked, gold_sets, ks=(1, 5)):
    return {f"P@{k}": np.mean([bool(set(r[:k]) & g) for r, g in zip(ranked, gold_sets)]) for k in ks}


def topk(queries, candidates, k=5):
    sims = queries @ candidates.T
    return np.argsort(-sims, axis=1)[:, :k]

# %% [markdown]
# ## 1. Tradução de palavras ES→PT (dicionário MUSE)

# %%
dic = load_muse_dictionary("es", "pt")
cand_words = emb_pt.words[:N_CANDIDATES]
cand_index = {w: i for i, w in enumerate(cand_words)}
dic = dic[dic.es.isin(set(emb_es.words[:N_CANDIDATES])) & dic.pt.isin(cand_index)]
gold = dic.groupby("es").pt.apply(lambda s: {cand_index[w] for w in s})
queries = rng.choice(gold.index.to_numpy(), size=N_WORD_QUERIES, replace=False)
gold_q = [gold[q] for q in queries]
identical = np.array([q in cand_index and cand_index[q] in g for q, g in zip(queries, gold_q)])
print(f"palavras ES com tradução no dicionário: {len(gold)} | consultas: {len(queries)} "
      f"| tradução de grafia idêntica: {identical.mean():.1%}")

# %%
ranked = {
    "MUSE (fastText alinhado)": topk(emb_es[list(queries)], emb_pt.matrix[:N_CANDIDATES]),
    "LaBSE (palavra isolada)": topk(encode(queries), encode(cand_words, cache=f"labse.pt{N_CANDIDATES // 1000}k")),
}
rows = []
for model, r in ranked.items():
    for subset, mask in [("todas", np.ones_like(identical)), ("grafia diferente", ~identical)]:
        rows.append({"modelo": model, "consultas": subset, "n": int(mask.sum()),
                     **precision_at_k(r[mask], [g for g, m in zip(gold_q, mask) if m])})
words_table = pd.DataFrame(rows)
save_table(words_table, "recuperacao_palavras")
words_table

# %%
examples = []
for q, g, i in zip(queries[:12], gold_q[:12], range(12)):
    examples.append({"ES": q, "tradução (dicionário)": ", ".join(cand_words[j] for j in g),
                     **{m: cand_words[r[i][0]] for m, r in ranked.items()}})
pd.DataFrame(examples)

# %% [markdown]
# ## 2. Tradução de frases PT↔ES (Tatoeba)

# %%
tat = load_tatoeba()
tat = tat[(tat.es != tat.pt)].drop_duplicates("es").drop_duplicates("pt")
sample = tat.sample(n=N_SENTENCES, random_state=SEED).reset_index(drop=True)
print(f"pares Tatoeba únicos: {len(tat)} | amostra: {len(sample)}")

TOKEN = re.compile(r"\w+", re.UNICODE)


def muse_sentence(texts, emb):
    out = np.zeros((len(texts), emb.matrix.shape[1]), dtype=np.float32)
    for i, t in enumerate(texts):
        toks = [w for w in TOKEN.findall(t.lower()) if w in emb.index]
        if toks:
            out[i] = emb[toks].mean(axis=0)
    return normalize(out)


sent_vecs = {
    "MUSE (média dos vetores)": (muse_sentence(sample.pt, emb_pt), muse_sentence(sample.es, emb_es)),
    "LaBSE (frase)": (encode(sample.pt), encode(sample.es)),
}
gold_s = [{i} for i in range(N_SENTENCES)]
rows = []
for model, (v_pt, v_es) in sent_vecs.items():
    rows.append({"modelo": model, "direção": "PT→ES", **precision_at_k(topk(v_pt, v_es), gold_s)})
    rows.append({"modelo": model, "direção": "ES→PT", **precision_at_k(topk(v_es, v_pt), gold_s)})
sent_table = pd.DataFrame(rows)
save_table(sent_table, "recuperacao_frases")
sent_table
