"""Corre en cadena las corridas de los modelos clásicos (a.i y a.ii) con scripts/rf.py, una por una.

    nohup uv run python scripts/correr_rf.py > resultados/rf_log.txt 2>&1 &     # todo (~1,5 h en CPU)
    uv run python scripts/correr_rf.py --modelo a.ii                             # solo a.ii (~10 min)
    uv run python scripts/correr_rf.py --solo A2hp_forma_tokens embeddings_hp    # algunas

- Retoma: las corridas ya terminadas (tienen `f1_por_clase.csv`) no se repiten; con --rehacer, sí. Los barridos
  cortados a la mitad siguen desde su `barrido.csv`.
- a.ii: A0 (piso), A1 (10 atributos de forma), A2 (+ n_tokens, el modelo reportado) y las dos con búsqueda de
  hiperparámetros. a.i: la base y la de búsqueda. Mismo protocolo de búsqueda para los dos (scripts/barrido_rf.py).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RF = RAIZ / "scripts" / "rf.py"
RESULTADOS = {"a.i": RAIZ / "resultados" / "rf_ai", "a.ii": RAIZ / "resultados" / "rf_aii"}

HP = "con búsqueda de hiperparámetros (scripts/barrido_rf.py: 21 candidatos, el mejor de cada tarea por F1 en val)"
CORRIDAS = [
    # (modelo, nombre, argumentos, notas)
    ("a.ii", "A0_mayoritaria", ["--mayoritaria"], ""),
    ("a.ii", "A1_forma", ["--atributos", "forma"], "a.ii con los 10 atributos de forma de la palabra"),
    ("a.ii", "A2_forma_tokens", ["--atributos", "completo", "--analisis"],
     "a.ii completo: 10 atributos de forma + n_tokens"),
    ("a.ii", "A1hp_forma", ["--atributos", "forma", "--barrido"], f"a.ii A1 {HP}"),
    ("a.ii", "A2hp_forma_tokens", ["--atributos", "completo", "--barrido", "--analisis"], f"a.ii A2 {HP}"),
    ("a.i", "embeddings", ["--analisis"], "a.i: promedio de embeddings de mBERT, configuración base"),
    ("a.i", "embeddings_hp", ["--barrido"], f"a.i {HP}"),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", choices=["a.i", "a.ii"], help="solo las de un modelo")
    ap.add_argument("--solo", nargs="+", metavar="NOMBRE", help="solo estas corridas")
    ap.add_argument("--rehacer", action="store_true", help="vuelve a correr las que ya estaban")
    a = ap.parse_args()

    for modelo, nombre, args, notas in CORRIDAS:
        if (a.modelo and modelo != a.modelo) or (a.solo and nombre not in a.solo):
            continue
        if (RESULTADOS[modelo] / nombre / "f1_por_clase.csv").exists() and not a.rehacer:
            log(f"{modelo} {nombre}: ya estaba")
            continue
        log(f"{modelo} {nombre}: arranca")
        cmd = [sys.executable, str(RF), "--modelo", modelo, "--nombre", nombre, *args, "--notas", notas]
        if subprocess.run(cmd).returncode:
            sys.exit(f"falló {modelo} {nombre}")
    log("todas listas")


if __name__ == "__main__":
    main()
