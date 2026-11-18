# lo que comparten scripts/rf.py, correr_rf.py y guardar_rf.py
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tp2 import atributos as A

RAIZ = Path(__file__).resolve().parents[2]
RF = RAIZ / "data" / "processed" / "rf"
RESULTADOS = {"a.i": RAIZ / "resultados" / "rf_ai", "a.ii": RAIZ / "resultados" / "rf_aii"}
SEED = 2026


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cargar(modelo, columnas):
    datos = {}
    for split in ("train", "val"):
        meta = pd.read_parquet(RF / f"{split}_palabras.parquet")
        y = np.load(RF / f"{split}_y.npy")
        if modelo == "a.i":
            X = np.load(RF / f"{split}_X_emb.npy")
        else:
            X = A.atributos(meta["palabra"], meta["n_tokens"] if columnas == "completo" else None)
        datos[split] = (X, y, meta)
    return datos
