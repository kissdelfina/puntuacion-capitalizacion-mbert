"""Arma la carpeta que se sube a Hugging Face Spaces: la app (space/), una copia de los scripts que predicen y los pesos
de las RNN elegidas, sin el estado del optimizador.

    uv run python space/preparar.py --modelos rnn_basica=RNN birnn_basica=BiRNN
    uv run hf upload USUARIO/NOMBRE-DEL-SPACE data/space . --repo-type space

`nombre=Etiqueta`: corrida de scripts/rnn.py (data/modelos/{nombre}/mejor.pt) y cómo se llama en la página; el orden
es el de la página. Con --ultimo usa ultimo.pt. La salida (por defecto data/space/) se borra y se arma de nuevo.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
SPACE = RAIZ / "space"
SCRIPTS = ["predecir.py", "rnn.py", "etiquetas.py", "metricas.py"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", required=True, metavar="NOMBRE=ETIQUETA")
    ap.add_argument("--ultimo", action="store_true", help="usa ultimo.pt en vez de mejor.pt")
    ap.add_argument("--salida", type=Path, default=RAIZ / "data" / "space")
    a = ap.parse_args()

    if a.salida.exists():
        assert (a.salida / "app.py").exists(), f"{a.salida} existe y no parece una carpeta de Space; no la borro"
        shutil.rmtree(a.salida)
    (a.salida / "codigo").mkdir(parents=True)
    (a.salida / "modelos").mkdir()
    for f in ["app.py", "requirements.txt", "README.md"]:
        shutil.copy(SPACE / f, a.salida / f)
    for f in SCRIPTS:
        shutil.copy(RAIZ / "scripts" / f, a.salida / "codigo" / f)

    lista = []
    for m in a.modelos:
        nombre, _, etiqueta = m.partition("=")
        ck = torch.load(RAIZ / "data" / "modelos" / nombre / ("ultimo.pt" if a.ultimo else "mejor.pt"), map_location="cpu")
        reducido = {"modelo": ck["modelo"], "config": ck["config"], "epoca": ck["epoca"]}
        torch.save(reducido, a.salida / "modelos" / f"{nombre}.pt")
        lista.append({"archivo": f"{nombre}.pt", "etiqueta": etiqueta or nombre, "corrida": nombre, "epoca": ck["epoca"]})
        mb = (a.salida / "modelos" / f"{nombre}.pt").stat().st_size / 1e6
        print(f"{nombre} → «{etiqueta or nombre}» · época {ck['epoca']} · {mb:.1f} MB")
    (a.salida / "modelos" / "modelos.json").write_text(json.dumps(lista, indent=2, ensure_ascii=False))
    print(f"listo: {a.salida}")


if __name__ == "__main__":
    main()
