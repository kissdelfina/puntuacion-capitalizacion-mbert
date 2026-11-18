# Arma el dataset del RF: una fila por palabra, sacadas de las mismas ventanas que usa la RNN.
# Train: 500 mil palabras balanceadas por su clase más rara. Val y test: 1 de cada 50 al azar.
# Con --sin-embeddings no calcula el promedio de embeddings (para a.ii no hace falta); las filas son las mismas.
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tp2.datos import SEED
from tp2.metricas import CLASES

RAIZ = Path(__file__).resolve().parents[1]
PROCESADOS = RAIZ / "data" / "processed"
SALIDA = PROCESADOS / "rf"
EMBEDDINGS = PROCESADOS / "mbert_word_embeddings.npy"

PALABRAS_TRAIN = 500_000
FRACCION_EVAL = 1 / 50
# de la más rara a la más común: cada palabra va al grupo de la primera que cumple
GRUPOS = ["cap2", "cap3", "¿", "?", ",", ".", "cap1", "ninguna"]
LOTE = 50_000


def palabras_de(split):
    t = pd.read_parquet(PROCESADOS / "tokens" / f"{split}.parquet")
    largos = t["n_tokens"].to_numpy()
    ids = np.concatenate(t["token_ids"].to_numpy())
    pal = np.concatenate(t["palabra_idx"].to_numpy()).astype(np.int32)
    ini, fin, cap = (np.concatenate(t[c].to_numpy()) for c in ("ini", "fin", "cap"))
    ventana = np.repeat(np.arange(len(t), dtype=np.int32), largos)
    primero = np.flatnonzero(np.r_[True, (pal[1:] != pal[:-1]) | (ventana[1:] != ventana[:-1])])
    ultimo = np.r_[primero[1:] - 1, len(pal) - 1]
    w = pd.DataFrame({"ventana": ventana[primero], "palabra_idx": pal[primero], "primero": primero, "ultimo": ultimo,
                      "ini": ini[primero], "fin": fin[ultimo], "cap": cap[primero]})
    return t, ids, w


def grupo(w):
    g = np.full(len(w), "ninguna", dtype=object)
    # de la más común a la más rara, así gana la rara
    for cond, k in [(w.cap == 1, "cap1"), (w.fin == 2, "."), (w.fin == 1, ","), (w.fin == 3, "?"), (w.ini == 1, "¿"),
                    (w.cap == 3, "cap3"), (w.cap == 2, "cap2")]:
        g[cond.to_numpy()] = k
    return g


# misma cantidad por grupo; los que no llegan entran enteros y lo que sobra se reparte entre los demás
def cuotas(disponibles, total):
    cuota, restantes, falta = {}, sorted(disponibles, key=disponibles.get), total
    for k, g in enumerate(restantes):
        cuota[g] = min(disponibles[g], falta // (len(restantes) - k))
        falta -= cuota[g]
    return cuota


def elegir(split, w, rng):
    if split == "train":
        disp = w["grupo"].value_counts().to_dict()
        cuota = cuotas(disp, PALABRAS_TRAIN)
        sel = np.concatenate([rng.choice(np.flatnonzero(w["grupo"].to_numpy() == g), cuota[g], replace=False)
                              for g in GRUPOS])
    else:
        cuota = None
        sel = rng.choice(len(w), int(len(w) * FRACCION_EVAL), replace=False)
    rng.shuffle(sel)
    return sel, cuota


def promedios(E, ids, primero, ultimo):
    X = np.empty((len(primero), E.shape[1]), np.float32)
    for a in range(0, len(primero), LOTE):
        p, u = primero[a:a + LOTE], ultimo[a:a + LOTE]
        n = u - p + 1
        pos = np.repeat(p - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
        X[a:a + LOTE] = np.add.reduceat(E[ids[pos]], np.r_[0, np.cumsum(n)[:-1]], axis=0) / n[:, None]
    return X


def procesar(split, E, rng):
    t0 = time.time()
    t, ids, w = palabras_de(split)
    w["grupo"] = grupo(w)
    sel, cuota = elegir(split, w, rng)
    s = w.iloc[sel].reset_index(drop=True)

    if E is not None:
        np.save(SALIDA / f"{split}_X_emb.npy",
                promedios(E, ids, s["primero"].to_numpy(), s["ultimo"].to_numpy()))
    y = s[["ini", "fin", "cap"]].to_numpy(np.int8)
    entradas = pd.read_parquet(PROCESADOS / "instancias" / f"{split}.parquet", columns=["id", "entrada"])
    assert (entradas["id"].to_numpy() == t["id"].to_numpy()).all()
    v = s["ventana"].to_numpy()
    palabras = [entradas["entrada"].iat[i].split()[j] for i, j in zip(v, s["palabra_idx"])]
    meta = pd.DataFrame({"id": t["id"].to_numpy()[v], "corpus": t["corpus"].to_numpy()[v],
                         "palabra_idx": s["palabra_idx"].to_numpy(), "n_palabras": t["n_palabras"].to_numpy()[v],
                         "palabra": palabras, "n_tokens": (s["ultimo"] - s["primero"] + 1).to_numpy(np.int16),
                         "grupo": s["grupo"].to_numpy(), "ini": y[:, 0], "fin": y[:, 1], "cap": y[:, 2]})

    np.save(SALIDA / f"{split}_y.npy", y)
    meta.to_parquet(SALIDA / f"{split}_palabras.parquet", index=False)

    n = len(s)
    m = {"palabras": n, "palabras_disponibles": int(len(w)), "cuotas": cuota,
         "grupos": {k: int(c) for k, c in s["grupo"].value_counts().items()},
         "clases_pct": {tarea: {nombre: round(100 * float((y[:, k] == c).mean()), 2) for c, nombre in enumerate(cl)}
                        for k, (tarea, cl) in enumerate(CLASES.items())},
         "segundos": round(time.time() - t0)}
    print(f"{split}: {n:,} palabras de {len(w):,} ({m['segundos']}s); " +
          "; ".join(f"{tarea} " + ", ".join(f"{k} {v} %" for k, v in d.items()) for tarea, d in m["clases_pct"].items()))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-embeddings", action="store_true")
    sin_emb = ap.parse_args().sin_embeddings
    E = None if sin_emb else np.load(EMBEDDINGS)
    SALIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    manifest = {"config": {"seed": SEED, "palabras_train": PALABRAS_TRAIN, "fraccion_eval": FRACCION_EVAL,
                           "grupos": GRUPOS, "embeddings": not sin_emb}}
    for split in ("train", "val", "test"):
        manifest[split] = procesar(split, E, rng)
    (SALIDA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
