"""Dataset del RF (modelos a.i y a.ii): una fila por palabra, sacada de las mismas ventanas que la RNN.

    python scripts/armar_rf.py                    # dataset completo
    python scripts/armar_rf.py --sin-embeddings   # todo menos {split}_X_emb.npy (modelo a.ii)
    python scripts/armar_rf.py --vecinos          # agrega {split}_X_vec.npy a un dataset ya armado

Entrada: data/processed/tokens/{split}.parquet, data/processed/instancias/{split}.parquet (para la palabra) y
data/processed/mbert_word_embeddings.npy (solo para los embeddings: con --sin-embeddings no hace falta).

Las filas elegidas son exactamente las mismas con y sin --sin-embeddings: el muestreo depende solo de la semilla,
los embeddings no tocan el generador aleatorio. Así a.i y a.ii se comparan fila a fila.
Salida en data/processed/rf/:
    {split}_X_emb.npy        float32 (N, 768): promedio de los embeddings de los tokens de la palabra (modelo a.i)
    {split}_y.npy            int8 (N, 3): columnas ini (0 nada, 1 '¿'), fin (0 nada, 1 ',', 2 '.', 3 '?'), cap (0-3)
    {split}_palabras.parquet qué palabra es cada fila (mismo orden): id de la ventana, corpus, palabra_idx,
                             n_palabras de la ventana, palabra, n_tokens, grupo de muestreo, etiquetas.
                             Sirve para mirar errores y para calcular los atributos a mano (a.ii) sobre las mismas
                             palabras.
    manifest.json            conteos por split, grupo y clase
    {split}_X_vec.npy        float32 (N, 1536), solo con --vecinos: embedding promedio de la palabra anterior y de la
                             siguiente dentro de la misma ventana (ceros si la palabra está en el borde). Se calcula
                             sobre las filas ya elegidas (lee {split}_palabras.parquet), así que no cambia el muestreo.

Muestreo (sin vecinos: cada palabra es un ejemplo independiente):
- train: 500 mil palabras "más o menos balanceadas". Cada palabra va al grupo de su clase más rara (cap 2 < cap 3 <
  '¿' < '?' < ',' < '.' < cap 1 < ninguna) y se toma la misma cantidad de cada grupo; si un grupo no alcanza (cap 2)
  entra entero y lo que sobra se reparte entre los demás. El entrenamiento queda balanceado; la evaluación no.
- val y test: 1 de cada 50 palabras, al azar (distribución natural). El test no se mira hasta el final.
Las filas quedan mezcladas: las primeras K son una submuestra al azar del mismo diseño.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROCESADOS = RAIZ / "data" / "processed"
SALIDA = PROCESADOS / "rf"
EMBEDDINGS = PROCESADOS / "mbert_word_embeddings.npy"

SEED = 42
PALABRAS_TRAIN = 500_000
FRACCION_EVAL = 1 / 50
# de la más rara a la más común: cada palabra va al grupo de la primera que cumple
GRUPOS = ["cap2", "cap3", "¿", "?", ",", ".", "cap1", "ninguna"]
LOTE = 50_000


def palabras_de(split):
    """Una entrada por palabra: ventana, palabra_idx, primer y último token (en el arreglo plano) y etiquetas."""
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
    for cond, k in [(w.cap == 1, "cap1"), (w.fin == 2, "."), (w.fin == 1, ","), (w.fin == 3, "?"), (w.ini == 1, "¿"),
                    (w.cap == 3, "cap3"), (w.cap == 2, "cap2")]:            # de la más común a la más rara: gana la rara
        g[cond.to_numpy()] = k
    return g


def cuotas(disponibles, total):
    """Misma cantidad por grupo; los que no alcanzan entran enteros y el resto se reparte entre los demás."""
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
    """Promedio de los embeddings de los tokens [primero, ultimo] de cada palabra, por lotes."""
    X = np.empty((len(primero), E.shape[1]), np.float32)
    for a in range(0, len(primero), LOTE):
        p, u = primero[a:a + LOTE], ultimo[a:a + LOTE]
        n = u - p + 1
        pos = np.repeat(p - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())   # índices de token, palabra a palabra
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
    clases = {"ini": ["nada", "¿"], "fin": ["nada", ",", ".", "?"], "cap": ["0", "1", "2", "3"]}
    m = {"palabras": n, "palabras_disponibles": int(len(w)), "cuotas": cuota,
         "grupos": {k: int(c) for k, c in s["grupo"].value_counts().items()},
         "clases_pct": {tarea: {nombre: round(100 * float((y[:, k] == c).mean()), 2) for c, nombre in enumerate(cl)}
                        for k, (tarea, cl) in enumerate(clases.items())},
         "segundos": round(time.time() - t0)}
    print(f"{split}: {n:,} palabras de {len(w):,} ({m['segundos']}s) · " +
          " · ".join(f"{tarea} " + ", ".join(f"{k} {v} %" for k, v in d.items()) for tarea, d in m["clases_pct"].items()),
          flush=True)
    return m


def vecinos(split, E):
    """Embeddings de la palabra anterior y la siguiente (misma ventana) para las filas de {split}_palabras.parquet."""
    t0 = time.time()
    t, ids, w = palabras_de(split)
    meta = pd.read_parquet(SALIDA / f"{split}_palabras.parquet", columns=["id", "palabra_idx", "n_palabras"])
    pos_ventana = pd.Series(np.arange(len(t)), index=t["id"].to_numpy())
    v = pos_ventana.loc[meta["id"].to_numpy()].to_numpy()
    inicio = np.r_[0, np.cumsum(t["n_palabras"].to_numpy())[:-1]]       # fila de w de la primera palabra de cada ventana
    fila = inicio[v] + meta["palabra_idx"].to_numpy()
    assert (w["ventana"].to_numpy()[fila] == v).all() and (w["palabra_idx"].to_numpy()[fila] == meta["palabra_idx"]).all()
    X = np.zeros((len(meta), 2 * E.shape[1]), np.float32)
    for k, (desp, hay) in enumerate([(-1, meta["palabra_idx"].to_numpy() > 0),
                                     (+1, meta["palabra_idx"].to_numpy() < meta["n_palabras"].to_numpy() - 1)]):
        f = fila[hay] + desp
        X[hay, k * E.shape[1]:(k + 1) * E.shape[1]] = promedios(E, ids, w["primero"].to_numpy()[f],
                                                                 w["ultimo"].to_numpy()[f])
    np.save(SALIDA / f"{split}_X_vec.npy", X)
    print(f"{split}: vecinos de {len(meta):,} palabras ({round(time.time() - t0)}s)", flush=True)


if __name__ == "__main__":
    import sys
    sin_emb = "--sin-embeddings" in sys.argv
    if sin_emb and "--vecinos" in sys.argv:
        raise SystemExit("--vecinos son embeddings: no se puede con --sin-embeddings")
    if not sin_emb and not EMBEDDINGS.exists():
        raise SystemExit(f"Falta {EMBEDDINGS}: generarlo con scripts/extraer_embeddings.py, "
                         f"o correr con --sin-embeddings si no se necesitan (modelo a.ii)")
    E = None if sin_emb else np.load(EMBEDDINGS)
    if "--vecinos" in sys.argv:
        for split in ("train", "val", "test"):
            vecinos(split, E)
        raise SystemExit
    SALIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    manifest = {"config": {"seed": SEED, "palabras_train": PALABRAS_TRAIN, "fraccion_eval": FRACCION_EVAL,
                           "grupos": GRUPOS, "embeddings": not sin_emb}}
    for split in ("train", "val", "test"):
        manifest[split] = procesar(split, E, rng)
    (SALIDA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
