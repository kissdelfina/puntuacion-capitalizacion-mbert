"""Nivel 3 del dataset: tokens de mBERT con sus etiquetas, listos para entrenar.

    uv run python scripts/tokenizar.py                     # train, val y test
    uv run python scripts/tokenizar.py --splits val test --csv-completo

Lee data/processed/instancias/{split}.parquet y escribe data/processed/tokens/{split}.parquet (una fila por ventana,
con listas por token) y {val,test}.csv en el formato de la cátedra. Las etiquetas pasan de la palabra a los tokens
como pide la consigna: `¿` al primero, el signo final al último y la capitalización a todos.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import BertTokenizerFast

from tp2 import etiquetas as E
from tp2.csv_catedra import EJEMPLO, SIMBOLO_FIN, SIMBOLO_INI

RAIZ = Path(__file__).resolve().parents[1]
INSTANCIAS = RAIZ / "data" / "processed" / "instancias"
SALIDA = RAIZ / "data" / "processed" / "tokens"
MODELO = "bert-base-multilingual-cased"
LOTE = 2000

INI = {c: i for i, c in enumerate(E.CLASES_INI)}
FIN = {c: i for i, c in enumerate(E.CLASES_FIN)}


def tokenizar_ventanas(tok, textos):
    """Para cada texto: (token_ids, palabra_idx, ini, fin, cap, n_palabras) a nivel token."""
    etiquetados = [E.etiquetar(t) for t in textos]
    enc = tok([[p for p, *_ in e] for e in etiquetados], is_split_into_words=True, add_special_tokens=False)
    out = []
    for k, e in enumerate(etiquetados):
        ids = enc["input_ids"][k]
        pal = enc.word_ids(k)
        n = len(ids)
        ini = np.zeros(n, np.int8)
        fin = np.zeros(n, np.int8)
        cap = np.zeros(n, np.int8)
        for j, w in enumerate(pal):
            _, i_w, f_w, c_w = e[w]
            cap[j] = c_w
            if j == 0 or pal[j - 1] != w:
                ini[j] = INI[i_w]
            if j == n - 1 or pal[j + 1] != w:
                fin[j] = FIN[f_w]
        out.append((np.asarray(ids, np.int32), np.asarray(pal, np.int16), ini, fin, cap, len(e)))
    return out


def verificar(tok):
    """El ejemplo de la consigna tiene que dar exactamente su CSV."""
    ids, _, ini, fin, cap, _ = tokenizar_ventanas(
        tok, ["¿Cuándo vamos a McDonald's? Ellos no vienen hoy. ¿Dónde están ahora?"])[0]
    obtenido = [(t, int(i), SIMBOLO_INI[a], SIMBOLO_FIN[b], int(c))
                for t, i, a, b, c in zip(tok.convert_ids_to_tokens(ids.tolist()), ids, ini, fin, cap)]
    assert obtenido == EJEMPLO, f"no reproduce el ejemplo de la consigna:\n{obtenido}"


def procesar(tok, split, n_csv):
    t0 = time.time()
    df = pd.read_parquet(INSTANCIAS / f"{split}.parquet", columns=["id", "corpus", "texto"])
    filas = []
    for a in range(0, len(df), LOTE):
        filas += tokenizar_ventanas(tok, df["texto"].iloc[a:a + LOTE].tolist())
        if (a // LOTE) % 50 == 0:
            print(f"  {split}: {a + LOTE:,} / {len(df):,} ventanas ({time.time() - t0:.0f}s)", flush=True)
    ids, pal, ini, fin, cap, n_pal = zip(*filas)
    tabla = pa.table({
        "id": df["id"].tolist(), "corpus": df["corpus"].tolist(),
        "n_palabras": pa.array(n_pal, pa.int32()), "n_tokens": pa.array([len(x) for x in ids], pa.int32()),
        "token_ids": pa.array(ids, pa.list_(pa.int32())), "palabra_idx": pa.array(pal, pa.list_(pa.int16())),
        "ini": pa.array(ini, pa.list_(pa.int8())), "fin": pa.array(fin, pa.list_(pa.int8())),
        "cap": pa.array(cap, pa.list_(pa.int8())),
    })
    pq.write_table(tabla, SALIDA / f"{split}.parquet")

    if split != "train":
        with open(SALIDA / f"{split}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instancia_id", "token_id", "token", "punt_inicial", "punt_final", "capitalización"])
            for k in range(len(filas) if n_csv is None else min(n_csv, len(filas))):
                tokens = tok.convert_ids_to_tokens(ids[k].tolist())
                for t, i, a, b, c in zip(tokens, ids[k], ini[k], fin[k], cap[k]):
                    w.writerow([k + 1, int(i), t, SIMBOLO_INI[a], SIMBOLO_FIN[b], int(c)])

    todos_ids = np.concatenate(ids)
    m = {"ventanas": len(df), "palabras": int(sum(n_pal)), "tokens": int(len(todos_ids)),
         "max_tokens_por_ventana": int(max(len(x) for x in ids)),
         "unk": int((todos_ids == tok.unk_token_id).sum()),
         "ini": dict(Counter(E.CLASES_INI[x] for x in np.concatenate(ini).tolist())),
         "fin": dict(Counter(E.CLASES_FIN[x] for x in np.concatenate(fin).tolist())),
         "cap": {str(k): v for k, v in sorted(Counter(np.concatenate(cap).tolist()).items())},
         "segundos": round(time.time() - t0)}
    print(f"{split}: {m['ventanas']:,} ventanas, {m['tokens']:,} tokens, {m['unk']:,} [UNK] en {m['segundos']}s",
          flush=True)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--csv-instancias", type=int, default=2000, help="ventanas en el CSV de val/test")
    ap.add_argument("--csv-completo", action="store_true", help="CSV de val/test con todas las ventanas")
    args = ap.parse_args()

    tok = BertTokenizerFast.from_pretrained(MODELO)
    verificar(tok)
    print("Verificación ok: el ejemplo de la consigna da exactamente su CSV.", flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    ruta = SALIDA / "manifest.json"
    manifest = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    for s in args.splits:
        manifest[s] = procesar(tok, s, None if args.csv_completo else args.csv_instancias)
    ruta.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
