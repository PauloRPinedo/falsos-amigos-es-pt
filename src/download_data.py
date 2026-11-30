"""Fase 1.1 — baixa os dados brutos do projeto para data/raw/.

Uso: .venv/bin/python src/download_data.py
Arquivos já baixados são mantidos (não baixa de novo).
"""
import io
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

FF_REPO = "https://raw.githubusercontent.com/pln-fing-udelar/false-friends/master/resources"
SEPULVEDA_FILES = [
    "sepulveda2011.txt",
    "sepulveda2011_training.txt",
    "sepulveda2011_testing.txt",
    "sepulveda2011_partials.txt",
    "translations.txt",
]

MUSE = "https://dl.fbaipublicfiles.com/arrival"
MUSE_FILES = {
    "muse/es-pt.txt": f"{MUSE}/dictionaries/es-pt.txt",
    "muse/pt-es.txt": f"{MUSE}/dictionaries/pt-es.txt",
    "muse/wiki.multi.es.vec": f"{MUSE}/vectors/wiki.multi.es.vec",
    "muse/wiki.multi.pt.vec": f"{MUSE}/vectors/wiki.multi.pt.vec",
}

# Versão fixa do Tatoeba no OPUS, para reprodutibilidade.
TATOEBA_ZIP = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/es-pt.txt.zip"

LEIPZIG_URL = "https://downloads.wortschatz-leipzig.de/corpora"
LEIPZIG = ["spa_wikipedia_2021_1M", "por_wikipedia_2021_1M"]


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"ok (já existe) {dest.relative_to(RAW)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"baixando {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def fetch_tatoeba() -> None:
    out = RAW / "tatoeba"
    if (out / "Tatoeba.es-pt.es").exists():
        print("ok (já existe) tatoeba/")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"baixando {TATOEBA_ZIP}")
    with urllib.request.urlopen(TATOEBA_ZIP) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            if name.endswith((".es", ".pt")):
                (out / Path(name).name).write_bytes(zf.read(name))


def fetch_leipzig() -> None:
    """Fase 2 — amostra da Wikipedia: 1 milhão de frases por língua (Leipzig Corpora Collection, CC BY)."""
    import tarfile
    out = RAW / "leipzig"
    out.mkdir(parents=True, exist_ok=True)
    for name in LEIPZIG:
        dest = out / f"{name}-sentences.txt"
        if dest.exists():
            print(f"ok (já existe) leipzig/{dest.name}")
            continue
        tmp = out / f"{name}.tar.gz.part"
        print(f"baixando {LEIPZIG_URL}/{name}.tar.gz")
        urllib.request.urlretrieve(f"{LEIPZIG_URL}/{name}.tar.gz", tmp)
        with tarfile.open(tmp) as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith("-sentences.txt"))
            dest.write_bytes(tf.extractfile(member).read())
        tmp.unlink()


def main() -> None:
    for name in SEPULVEDA_FILES:
        fetch(f"{FF_REPO}/{name}", RAW / "sepulveda" / name)
    for rel, url in MUSE_FILES.items():
        fetch(url, RAW / rel)
    fetch_tatoeba()
    fetch_leipzig()


if __name__ == "__main__":
    main()
