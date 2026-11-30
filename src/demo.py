"""Demo: classifica pares ES–PT como cognato ou falso amigo com o baseline (Castro et al., MUSE + SVM).

O classificador é treinado com as features em cache (data/processed/baseline_features.csv,
geradas por notebooks/02_baseline). Se um par consultado estiver na lista anotada, ele é
retirado do treino antes de prever, para que a demo não "cole" a resposta.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffcore as ff  # noqa: E402

EXEMPLOS = [
    "exquisito/esquisito", "apellido/apelido", "polvo/polvo", "oficina/oficina",
    "rato/rato", "largo/largo", "abierto/aberto", "nación/nação", "familia/família",
]
FEATURES = ["dist", "ordinal", "dist_vizinhos"]
COR = {1: "\033[32m", 0: "\033[31m", "fim": "\033[0m", "dim": "\033[2m"}


def parse_par(texto: str) -> tuple[str, str]:
    es, sep, pt = texto.strip().lower().partition("/")
    if not sep or not es or not pt:
        raise ValueError(f"use o formato es/pt (recebido: {texto!r})")
    return es.strip(), pt.strip()


class Demo:
    def __init__(self):
        cache = ff.PROCESSED / "baseline_features.csv"
        if not cache.exists():
            sys.exit("Falta data/processed/baseline_features.csv: execute antes notebooks/02_baseline.py")
        print(f"{COR['dim']}Carregando vetores MUSE (ES e PT)...{COR['fim']}", flush=True)
        self.emb_es = ff.Embeddings.load_muse("es")
        self.emb_pt = ff.Embeddings.load_muse("pt")
        self.treino = pd.read_csv(cache, keep_default_na=False)
        self.gold = {(r.es, r.pt): r.label for r in ff.load_pairs("all").itertuples()}

    def classificar(self, es: str, pt: str) -> None:
        faltam = [w for w, emb in ((es, self.emb_es), (pt, self.emb_pt)) if w not in emb]
        if faltam:
            print(f"\n{es} / {pt}: fora do vocabulário MUSE ({', '.join(faltam)}); não dá para classificar.")
            return

        par = pd.DataFrame({"es": [es], "pt": [pt]})
        x = ff.castro_features(par, self.emb_es, self.emb_pt)
        treino = self.treino[~((self.treino.es == es) & (self.treino.pt == pt))]
        modelo = make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(), ensemble=False))
        modelo.fit(treino[FEATURES].to_numpy(), treino.label.to_numpy())
        p_cognato = modelo.predict_proba(x)[0, list(modelo.classes_).index(1)]
        pred = int(p_cognato >= 0.5)

        vizinhos = self.emb_pt.nearest(self.emb_es[es][None, :], 5, limit=50_000)[0]
        nome = ff.LABEL_NAMES[pred]
        print(f"\n{es} (ES) / {pt} (PT)  →  {COR[pred]}{nome.upper()}{COR['fim']}"
              f"  (P(cognato) = {p_cognato:.2f})")
        print(f"  {'cosseno MUSE':<22}{1 - x[0, 0]:>8.3f}   média: cognatos 0,72 · falsos amigos 0,46")
        print(f"  {'ranking':<22}{int(x[0, 1]):>8d}   palavras PT mais próximas de '{pt}' do que '{es}'")
        print(f"  {'semelhança de grafia':<22}{ff.edit_similarity(es, pt):>8.3f}   (não usada pelo SVM)")
        print(f"  {'vizinhos PT':<22}  {', '.join(self.emb_pt.words[i] for i in vizinhos)}")
        if (es, pt) in self.gold:
            real = self.gold[(es, pt)]
            ok = "✓ acertou" if real == pred else "✗ errou"
            print(f"  lista anotada: {ff.LABEL_NAMES[real]}  {ok}  {COR['dim']}(par retirado do treino){COR['fim']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pares", nargs="*", help="pares no formato es/pt")
    ap.add_argument("-i", "--interativo", action="store_true", help="digitar pares um a um")
    args = ap.parse_args()

    demo = Demo()
    pares = args.pares or ([] if args.interativo else EXEMPLOS)
    for texto in pares:
        try:
            demo.classificar(*parse_par(texto))
        except ValueError as e:
            print(f"\n{e}")

    if args.interativo:
        print("\nDigite pares es/pt (Enter vazio para sair).")
        while (texto := input("> ").strip()):
            try:
                demo.classificar(*parse_par(texto))
            except ValueError as e:
                print(e)


if __name__ == "__main__":
    main()
