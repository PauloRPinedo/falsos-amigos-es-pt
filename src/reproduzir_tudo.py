"""Modo completo: baixa os dados brutos, executa os notebooks 01–07 e atualiza data/projeto/.

Uso (na raiz do repositório, com requirements-completo.txt instalado):
    python src/reproduzir_tudo.py
Leva cerca de 1 h em CPU e precisa de ~7 GB de disco.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ["01_eda", "02_baseline", "03_recuperacao", "04_classificacao",
             "05_mineracao", "06_validacao", "07_figuras"]


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "src" / "download_data.py")], check=True)
    for name in NOTEBOOKS:
        print(f"executando {name} ...", flush=True)
        subprocess.run([sys.executable, "-m", "jupytext", "--to", "ipynb", "--execute", f"{name}.py"],
                       cwd=ROOT / "notebooks", check=True)

    sys.path.insert(0, str(ROOT / "src"))
    from ffcore import PROCESSED, TABLES

    out = ROOT / "data" / "projeto"
    copies = {
        PROCESSED / "fase2_features.csv": "features.csv",
        TABLES / "mineracao_candidatos.csv": "candidatos_mineracao.csv",
        PROCESSED / "validacao_chave.csv": "validacao_chave.csv",
        PROCESSED / "fase2_erros_muse.csv": "erros_muse.csv",
    }
    for src, dst in copies.items():
        shutil.copy(src, out / dst)
    print("data/projeto/ atualizado.")


if __name__ == "__main__":
    main()
