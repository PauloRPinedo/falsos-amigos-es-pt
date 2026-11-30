"""Funções compartilhadas do projeto: carga dos dados, embeddings, features e métricas."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SEED = 42

LABEL_NAMES = {1: "cognato", 0: "falso amigo", -1: "só tradução"}

SPLIT_FILES = {
    "all": "sepulveda2011.txt",
    "train": "sepulveda2011_training.txt",
    "test": "sepulveda2011_testing.txt",
}


# ---------------------------------------------------------------- dados

def load_pairs(split: str = "all", binary: bool = True) -> pd.DataFrame:
    """Pares de Sepúlveda & Aluísio (2011): colunas es, pt, label (1 cognato, 0 falso amigo, -1 só tradução)."""
    df = pd.read_csv(
        RAW / "sepulveda" / SPLIT_FILES[split], sep=" ", header=None,
        names=["es", "pt", "label"], dtype={"es": str, "pt": str, "label": int},
        keep_default_na=False,
    )
    if binary:
        df = df[df.label != -1].reset_index(drop=True)
    return df


def load_translations() -> pd.DataFrame:
    """Léxico bilíngue ES–PT do repositório de Castro et al. (usado para aprender a transformação linear)."""
    return pd.read_csv(RAW / "sepulveda" / "translations.txt", sep=" ", header=None,
                       names=["es", "pt"], dtype=str, keep_default_na=False)


def load_muse_dictionary(src: str = "es", tgt: str = "pt") -> pd.DataFrame:
    return pd.read_csv(RAW / "muse" / f"{src}-{tgt}.txt", sep="\t", header=None,
                       names=[src, tgt], dtype=str, keep_default_na=False, quoting=3)


def load_tatoeba() -> pd.DataFrame:
    base = RAW / "tatoeba" / "Tatoeba.es-pt"
    es = Path(f"{base}.es").read_text(encoding="utf-8").splitlines()
    pt = Path(f"{base}.pt").read_text(encoding="utf-8").splitlines()
    return pd.DataFrame({"es": es, "pt": pt})


# ---------------------------------------------------------------- embeddings

class Embeddings:
    """Vetores de palavras com linhas normalizadas (norma 1), na ordem de frequência do arquivo."""

    def __init__(self, words: list[str], vectors: np.ndarray):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.matrix = (vectors / np.maximum(norms, 1e-12)).astype(np.float32)

    @classmethod
    def load_muse(cls, lang: str) -> "Embeddings":
        """Vetores fastText alinhados do MUSE (wiki.multi.<lang>.vec), com cache em data/processed/."""
        cache_words = PROCESSED / f"muse.{lang}.words.txt"
        cache_vecs = PROCESSED / f"muse.{lang}.npy"
        if cache_vecs.exists():
            words = cache_words.read_text(encoding="utf-8").split("\n")
            return cls(words, np.load(cache_vecs))
        words, rows, seen = [], [], set()
        with open(RAW / "muse" / f"wiki.multi.{lang}.vec", encoding="utf-8") as f:
            n, dim = map(int, f.readline().split())
            for line in f:
                word, rest = line.rstrip("\n").split(" ", 1)
                vec = np.array(rest.split(), dtype=np.float32)
                if vec.shape[0] != dim or word in seen:
                    continue
                seen.add(word)
                words.append(word)
                rows.append(vec)
        vectors = np.vstack(rows)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        cache_words.write_text("\n".join(words), encoding="utf-8")
        np.save(cache_vecs, vectors)
        return cls(words, vectors)

    def __contains__(self, word: str) -> bool:
        return word in self.index

    def __len__(self) -> int:
        return len(self.words)

    def __getitem__(self, words) -> np.ndarray:
        if isinstance(words, str):
            return self.matrix[self.index[words]]
        return self.matrix[[self.index[w] for w in words]]

    def nearest(self, queries: np.ndarray, k: int, limit: int | None = None) -> np.ndarray:
        """Índices dos k vizinhos mais próximos (cosseno) entre as `limit` palavras mais frequentes."""
        cand = self.matrix if limit is None else self.matrix[:limit]
        out = []
        for start in range(0, len(queries), 1024):
            sims = queries[start:start + 1024] @ cand.T
            top = np.argpartition(-sims, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
            out.append(np.take_along_axis(top, order, axis=1))
        return np.vstack(out)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- features

def edit_similarity(a: str, b: str) -> float:
    """1 − distância de Levenshtein normalizada (1 = grafia idêntica)."""
    return Levenshtein.normalized_similarity(a, b)


def learn_linear_map(src: Embeddings, tgt: Embeddings, lexicon: pd.DataFrame,
                     src_col: str = "es", tgt_col: str = "pt") -> tuple[np.ndarray, int]:
    """Transformação linear de Mikolov et al. (2013) por mínimos quadrados, como em Castro et al. (2018).

    Os pares do léxico que também estão na lista de Sepúlveda devem ser retirados antes (evita vazamento).
    Retorna a matriz e o número de pares usados.
    """
    lex = lexicon[lexicon[src_col].isin(src.index) & lexicon[tgt_col].isin(tgt.index)]
    T, *_ = np.linalg.lstsq(src[lex[src_col].tolist()], tgt[lex[tgt_col].tolist()], rcond=None)
    return T.astype(np.float32), len(lex)


def castro_features(pairs: pd.DataFrame, emb_es: Embeddings, emb_pt: Embeddings,
                    T: np.ndarray | None = None, n_neighbors: int = 5) -> np.ndarray:
    """As 3 features de Castro et al. (2018), na direção ES→PT.

    1. distância de cosseno entre T(v_es) e v_pt;
    2. número de vetores PT mais próximos de v_pt do que T(v_es) (o "ordinal");
    3. soma das distâncias entre v_pt e T(v) para os 5 vizinhos ES mais próximos de v_es.
    """
    T = np.eye(emb_es.matrix.shape[1], dtype=np.float32) if T is None else T
    v_es = emb_es[pairs.es.tolist()]
    v_pt = emb_pt[pairs.pt.tolist()]
    trans = normalize(v_es @ T)
    sim = np.sum(trans * v_pt, axis=1)
    dist = 1 - sim

    ordinal = np.empty(len(pairs))
    for start in range(0, len(pairs), 256):
        sims_all = v_pt[start:start + 256] @ emb_pt.matrix.T
        ordinal[start:start + 256] = (sims_all > sim[start:start + 256, None]).sum(axis=1) - 1

    neigh = emb_es.nearest(v_es, n_neighbors + 1)[:, 1:]  # descarta a própria palavra
    neigh_trans = normalize(emb_es.matrix[neigh] @ T)  # (n, k, d)
    dist_closest = np.sum(1 - np.einsum("nkd,nd->nk", neigh_trans, v_pt), axis=1)

    return np.column_stack([dist, ordinal, dist_closest])


# ---------------------------------------------------------------- métricas e saída

def classification_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    return {
        "acurácia": accuracy_score(y_true, y_pred),
        "F1 cognato": f1_score(y_true, y_pred, pos_label=1),
        "F1 falso amigo": f1_score(y_true, y_pred, pos_label=0),
        "F1 macro": f1_score(y_true, y_pred, average="macro"),
    }


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".3f") -> None:
    """Salva em results/tables/<name>.csv e .md."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=floatfmt) + "\n", encoding="utf-8")


def save_figure(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Teste de McNemar exato (binomial) entre dois classificadores avaliados nos mesmos exemplos."""
    from scipy.stats import binomtest
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    only_a = int(((pred_a == y_true) & (pred_b != y_true)).sum())
    only_b = int(((pred_a != y_true) & (pred_b == y_true)).sum())
    n = only_a + only_b
    p = binomtest(min(only_a, only_b), n, 0.5).pvalue if n else 1.0
    return {"só A acerta": only_a, "só B acerta": only_b, "p-valor": p}


# ---------------------------------------------------------------- Fase 2: corpus da Wikipedia

LEIPZIG_FILES = {"es": "spa_wikipedia_2021_1M", "pt": "por_wikipedia_2021_1M"}
WORD = re.compile(r"[^\W\d_]+")


def tokenize(text: str) -> list[str]:
    """Palavras em minúsculas (só letras; números e pontuação são descartados)."""
    return WORD.findall(text.lower())


def load_sentences(lang: str) -> list[str]:
    """As 1 milhão de frases da Wikipedia (Leipzig Corpora Collection, 2021) da língua."""
    path = RAW / "leipzig" / f"{LEIPZIG_FILES[lang]}-sentences.txt"
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t", 1)[1] for line in f]


class Corpus:
    """Corpus tokenizado: ids das palavras (vocabulário em ordem de frequência) e início de cada frase."""

    def __init__(self, vocab: list[str], counts: np.ndarray, ids: np.ndarray, offsets: np.ndarray):
        self.vocab, self.counts, self.ids, self.offsets = vocab, counts, ids, offsets
        self.index = {w: i for i, w in enumerate(vocab)}

    @classmethod
    def load(cls, lang: str) -> "Corpus":
        """Tokeniza as frases da Wikipedia uma vez e guarda o resultado em data/processed/."""
        stem = PROCESSED / f"wiki.{lang}"
        files = [Path(f"{stem}.{s}") for s in ("vocab.txt", "counts.npy", "ids.npy", "offsets.npy")]
        if all(p.exists() for p in files):
            return cls(files[0].read_text(encoding="utf-8").split("\n"),
                       *(np.load(p) for p in files[1:]))
        first_seen: dict[str, int] = {}
        ids, offsets = [], [0]
        for sentence in load_sentences(lang):
            toks = tokenize(sentence)
            ids.extend(first_seen.setdefault(t, len(first_seen)) for t in toks)
            offsets.append(len(ids))
        ids = np.array(ids, dtype=np.int32)
        counts = np.bincount(ids, minlength=len(first_seen))
        order = np.argsort(-counts, kind="stable")  # novo id = posição no ranking de frequência
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        words = list(first_seen)
        vocab = [words[i] for i in order]
        corpus = cls(vocab, counts[order], rank[ids].astype(np.int32), np.array(offsets, dtype=np.int64))
        PROCESSED.mkdir(parents=True, exist_ok=True)
        files[0].write_text("\n".join(vocab), encoding="utf-8")
        for p, arr in zip(files[1:], (corpus.counts, corpus.ids, corpus.offsets)):
            np.save(p, arr)
        return corpus

    def count(self, word: str) -> int:
        i = self.index.get(word)
        return 0 if i is None else int(self.counts[i])

    def sentence_of_token(self) -> np.ndarray:
        """Para cada token, o número da frase em que ele está."""
        return np.repeat(np.arange(len(self.offsets) - 1, dtype=np.int32), np.diff(self.offsets))

    def _lookup(self, words: list[str]) -> np.ndarray:
        """Mapa id do vocabulário → posição em `words` (−1 se a palavra não está em `words`)."""
        out = np.full(len(self.vocab), -1, dtype=np.int32)
        for j, w in enumerate(words):
            if w in self.index:
                out[self.index[w]] = j
        return out

    def cooccurrence(self, targets: list[str], contexts: list[str], window: int = 5):
        """Contagens de coocorrência (janela simétrica ±window, sem cruzar frases), matriz esparsa
        len(targets) × len(contexts)."""
        from scipy.sparse import coo_matrix
        t_of, c_of = self._lookup(targets)[self.ids], self._lookup(contexts)[self.ids]
        sent = self.sentence_of_token()
        shape = (len(targets), len(contexts))
        total = None
        for d in range(1, window + 1):
            same = sent[:-d] == sent[d:]
            for t, c in ((t_of[:-d], c_of[d:]), (t_of[d:], c_of[:-d])):
                m = same & (t >= 0) & (c >= 0)
                part = coo_matrix((np.ones(int(m.sum()), dtype=np.float32), (t[m], c[m])), shape=shape).tocsr()
                total = part if total is None else total + part
        return total

    def sentences_with(self, words: list[str], k: int, seed: int = SEED) -> dict[str, list[int]]:
        """Até k frases (sorteadas) que contêm cada palavra; retorna os números das frases."""
        t_of = self._lookup(words)[self.ids]
        pos = np.flatnonzero(t_of >= 0)
        sent = np.searchsorted(self.offsets, pos, side="right") - 1
        df = pd.DataFrame({"w": t_of[pos], "s": sent}).drop_duplicates()
        df = df.sample(frac=1, random_state=seed).groupby("w").head(k)
        return {words[w]: sorted(g.s.tolist()) for w, g in df.groupby("w")}


def capitalized_ratio(lang: str, words) -> dict[str, float]:
    """Fração das ocorrências de cada palavra escritas com maiúscula fora do início da frase.

    Valores altos indicam nome próprio (*Helga*, *Murcia*) ou palavra estrangeira citada como nome.
    """
    words = set(words)
    total, upper = dict.fromkeys(words, 0), dict.fromkeys(words, 0)
    for sentence in load_sentences(lang):
        for k, m in enumerate(WORD.finditer(sentence)):
            tok = m.group()
            low = tok.lower()
            if low in words and k > 0:
                total[low] += 1
                upper[low] += tok[0].isupper()
    return {w: upper[w] / total[w] if total[w] else 0.0 for w in words}


def ppmi(counts, alpha: float = 0.75):
    """PPMI com suavização da distribuição de contextos (Levy, Goldberg & Dagan, 2015)."""
    from scipy.sparse import csr_matrix
    coo = counts.tocoo()
    row = np.asarray(counts.sum(axis=1)).ravel()
    col = np.asarray(counts.sum(axis=0)).ravel() ** alpha
    pmi = np.log(coo.data * col.sum() / (row[coo.row] * col[coo.col]))
    keep = pmi > 0
    return csr_matrix((pmi[keep].astype(np.float32), (coo.row[keep], coo.col[keep])), shape=counts.shape)


def bow_ppmi_space(corpus_es: Corpus, corpus_pt: Corpus, dictionary: pd.DataFrame,
                   targets_es: list[str], targets_pt: list[str], n_context: int = 20_000,
                   window: int = 5) -> tuple[Embeddings, Embeddings, list[str]]:
    """Vetores BoW de contexto + PPMI num espaço comum ES–PT (Rapp, 1999; Fung, 1998).

    As dimensões são palavras de contexto PT (entre as n_context mais frequentes). Cada palavra de contexto
    ES (entre as n_context mais frequentes) é levada à sua tradução PT pelo dicionário, escolhendo a tradução
    mais frequente; as contagens são somadas antes do PPMI. Só ficam as dimensões PT alcançadas por alguma
    palavra ES. O dicionário já deve vir sem os pares da lista avaliada (evita vazamento).
    Retorna os embeddings ES, PT e os nomes das dimensões.
    """
    from scipy.sparse import csr_matrix
    ctx_es, ctx_pt = corpus_es.vocab[:n_context], corpus_pt.vocab[:n_context]
    pt_rank = {w: i for i, w in enumerate(ctx_pt)}
    es_rank = {w: i for i, w in enumerate(ctx_es)}
    dic = dictionary[dictionary.es.isin(es_rank) & dictionary.pt.isin(pt_rank)]
    dic = dic.assign(r=dic.pt.map(pt_rank)).sort_values("r").drop_duplicates("es")
    dims = np.array(sorted(set(dic.r)))
    dim_of = {d: j for j, d in enumerate(dims)}
    proj = csr_matrix((np.ones(len(dic), dtype=np.float32),
                       (dic.es.map(es_rank).to_numpy(), [dim_of[r] for r in dic.r])),
                      shape=(len(ctx_es), len(dims)))
    counts_es = corpus_es.cooccurrence(targets_es, ctx_es, window) @ proj
    counts_pt = corpus_pt.cooccurrence(targets_pt, ctx_pt, window)[:, dims]
    emb_es = Embeddings(targets_es, ppmi(counts_es).toarray())
    emb_pt = Embeddings(targets_pt, ppmi(counts_pt).toarray())
    return emb_es, emb_pt, [ctx_pt[d] for d in dims]


def encode_cached(model, texts, cache: str | None = None, batch_size: int = 128) -> np.ndarray:
    """Codifica textos com um SentenceTransformer (vetores normalizados), com cache em data/processed/."""
    path = PROCESSED / f"{cache}.npy" if cache else None
    if path and path.exists():
        return np.load(path)
    vecs = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    if path:
        np.save(path, vecs)
    return vecs
