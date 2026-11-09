"""Nivel 2 del dataset: ventanas de texto corrido, divididas en train/val/test (ver docs/plan_datos.md).

    python scripts/armar_instancias.py                    # todos los corpus
    python scripts/armar_instancias.py --escala 0.05      # prueba rápida (5 % de los documentos y de las cuotas)

Entrada: data/processed/limpio/{corpus}.jsonl (nivel 1).
Salida en data/processed/instancias/:
    {train,val,test}.parquet -> una fila por ventana: id, corpus, doc_id, grupo, split, texto (original, con signos y
                                mayúsculas), entrada (minúscula y sin signos), n_palabras, n_preguntas, n_aperturas,
                                tiene_pregunta, cortada, patron
    manifest.json            -> configuración, conteos por corpus y split, avisos

Pasos:
1. split por grupo: crc32(grupo) % 100 -> 0-69 train, 70-84 val, 85-99 test (estable al regenerar);
2. ventanas de 20-60 palabras sobre el texto corrido de cada documento, sin solaparse y sin perder palabras: el borde
   cae en un fin de oración, salvo en ~8 % de los bordes, que caen a mitad de oración (lo que queda de la oración pasa
   a la ventana siguiente). El resto final de menos de 20 palabras se descarta;
3. duplicados: hash de la entrada; se sacan los repetidos dentro de cada split y de val/test los que están en train;
4. train por corpus: cuota = peso x 25 M de palabras, primero las ventanas con pregunta (hasta el 50 % de la cuota) y
   el resto al azar; val y test: todas sus ventanas (distribución natural).
"""
import argparse
import bisect
import hashlib
import json
import random
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import etiquetas as E  # noqa: E402
from limpiar import PESOS, PRESUPUESTO_TRAIN, SEED  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
LIMPIO = RAIZ / "data" / "processed" / "limpio"
SALIDA = RAIZ / "data" / "processed" / "instancias"

SPLITS = {"train": range(0, 70), "val": range(70, 85), "test": range(85, 100)}
MIN_PALABRAS, MAX_PALABRAS = 20, 60
PROB_BORDE_CORTADO = 0.08     # cada borde cortado deja 2 ventanas cortadas: ~15 % de las ventanas
TOPE_PREGUNTAS = 0.5          # en train, las ventanas con pregunta llegan como mucho al 50 % de la cuota del corpus
MIN_PREGUNTAS_EVAL = 100      # aviso si un corpus queda con menos preguntas en val o test


def split_de(grupo):
    r = zlib.crc32(grupo.encode()) % 100
    return next(s for s, rango in SPLITS.items() if r in rango)


def es_palabra(token):
    return any(c.isalnum() for c in token)


def patron(tipos):
    """'AAQA' -> 'A→Q→A'. Lo que no es A, Q, A→Q, Q→A ni A→Q→A queda como 'otro'."""
    comprimido = [t for k, t in enumerate(tipos) if k == 0 or t != tipos[k - 1]]
    p = "→".join(comprimido)
    return p if p in {"A", "Q", "A→Q", "Q→A", "A→Q→A"} else "otro"


def ventanas_documento(doc):
    """Corta el texto corrido del documento en ventanas de 20-60 palabras, una tras otra. Devuelve dicts sin las
    columnas de split."""
    rng = random.Random(f"{SEED}-{doc['doc_id']}")
    toks, bordes = [], {0}                      # bordes: índices de token donde empieza una oración
    for o in doc["oraciones"]:
        toks += o.split()
        bordes.add(len(toks))
    n = len(toks)
    acum = [0]                                  # acum[i] = palabras en toks[:i]
    for t in toks:
        acum.append(acum[-1] + es_palabra(t))
    fines = sorted(bordes)

    out, ini, k = [], 0, 0
    while acum[n] - acum[ini] >= MIN_PALABRAS:
        largo = rng.randint(MIN_PALABRAS, MAX_PALABRAS)
        # fines de oración posibles: dejan entre 20 y 60 palabras
        candidatos = []
        for f in fines[bisect.bisect_right(fines, ini):]:
            p = acum[f] - acum[ini]
            if p > MAX_PALABRAS:
                break
            if p >= MIN_PALABRAS:
                candidatos.append(f)
        if candidatos and rng.random() >= PROB_BORDE_CORTADO:
            fin = min(candidatos, key=lambda f: abs(acum[f] - acum[ini] - largo))
        else:
            # a mitad de oración (sorteado, o porque no hay fin de oración entre 20 y 60 palabras)
            fin = bisect.bisect_left(acum, acum[ini] + largo)
            while fin < n and not es_palabra(toks[fin]):   # los signos sueltos van con la palabra anterior
                fin += 1
            fin = min(fin, n)
        tramo = toks[ini:fin]
        texto = " ".join(tramo)
        etiq = E.etiquetar(texto)
        # tipo de cada pedazo de oración dentro de la ventana
        cortes = [b for b in fines if ini < b < fin]
        pedazos = [" ".join(toks[a:b]) for a, b in zip([ini] + cortes, cortes + [fin])]
        tipos = ["Q" if "?" in p else "A" for p in pedazos]
        n_preg = sum(f == "?" for _, _, f, _ in etiq)
        out.append({
            "id": f"{doc['doc_id']}-v{k}", "corpus": doc["corpus"], "doc_id": doc["doc_id"], "grupo": doc["grupo"],
            "texto": texto, "entrada": " ".join(p for p, *_ in etiq), "n_palabras": len(etiq),
            "n_preguntas": n_preg, "n_aperturas": sum(i == "¿" for _, i, _, _ in etiq),
            "tiene_pregunta": n_preg > 0, "cortada": ini not in bordes or fin not in bordes,
            "patron": patron(tipos),
        })
        ini, k = fin, k + 1
    return out


def ventanas_corpus(corpus, escala):
    """Todas las ventanas de un corpus (con su split). Con escala < 1 se usa solo esa fracción de los documentos."""
    filas, t0 = [], time.time()
    with open(LIMPIO / f"{corpus}.jsonl", encoding="utf-8") as f:
        for linea in f:
            doc = json.loads(linea)
            if escala < 1 and zlib.crc32(doc["doc_id"].encode()) % 10_000 >= escala * 10_000:
                continue
            split = split_de(doc["grupo"])
            for v in ventanas_documento(doc):
                v["split"] = split
                filas.append(v)
    df = pd.DataFrame(filas)
    print(f"  {corpus}: {len(df):,} ventanas, {df['n_palabras'].sum():,} palabras ({time.time() - t0:.0f}s)",
          flush=True)
    return corpus, df


def huella(entrada):
    return hashlib.blake2b(entrada.encode(), digest_size=8).digest()


def sacar_duplicados(df):
    """Duplicados exactos (por la entrada) dentro de cada split, y de val/test los que están en train."""
    df = df.assign(_h=df["entrada"].map(huella))
    antes = df.groupby(["corpus", "split"]).size()
    df = df.drop_duplicates(["split", "_h"])
    en_train = set(df.loc[df["split"] == "train", "_h"])
    df = df[(df["split"] == "train") | ~df["_h"].isin(en_train)]
    sacadas = (antes - df.groupby(["corpus", "split"]).size()).fillna(0).astype(int)
    return df.drop(columns="_h"), sacadas


def elegir_train(df, cuota, rng):
    """Cuota en palabras. Si las ventanas con pregunta ya son >= 50 % de las palabras del pool, se elige al azar
    (OpenSubtitles); si no, primero las ventanas con pregunta hasta el 50 % de la cuota y el resto al azar."""
    df = df.sample(frac=1, random_state=rng.randrange(2**32))
    if df["n_palabras"].sum() <= cuota:
        return df                                         # no alcanza (TED): entra entero
    preg, resto = df[df["tiene_pregunta"]], df[~df["tiene_pregunta"]]
    if preg["n_palabras"].sum() >= TOPE_PREGUNTAS * df["n_palabras"].sum():
        return df[df["n_palabras"].cumsum() <= cuota]
    preg = preg[preg["n_palabras"].cumsum() <= TOPE_PREGUNTAS * cuota]
    resto = resto[resto["n_palabras"].cumsum() <= cuota - preg["n_palabras"].sum()]
    return pd.concat([preg, resto])


def resumen(df):
    return {"ventanas": int(len(df)), "palabras": int(df["n_palabras"].sum()),
            "preguntas": int(df["n_preguntas"].sum()), "aperturas": int(df["n_aperturas"].sum()),
            "pct_ventanas_con_pregunta": round(100 * df["tiene_pregunta"].mean(), 1) if len(df) else 0.0,
            "pct_cortadas": round(100 * df["cortada"].mean(), 1) if len(df) else 0.0,
            "patrones": {k: int(v) for k, v in df["patron"].value_counts().items()}}


def main(corpora, escala, procesos):
    t0 = time.time()
    print(f"Armando ventanas de {len(corpora)} corpus ({procesos} procesos)...", flush=True)
    with ProcessPoolExecutor(procesos) as ex:
        por_corpus = dict(ex.map(ventanas_corpus, corpora, [escala] * len(corpora)))
    todas = pd.concat(por_corpus.values(), ignore_index=True)
    todas, sacadas = sacar_duplicados(todas)

    rng = random.Random(f"{SEED}-seleccion")
    manifest = {"config": {"seed": SEED, "escala": escala, "splits": {s: [r.start, r.stop] for s, r in SPLITS.items()},
                           "palabras_por_ventana": [MIN_PALABRAS, MAX_PALABRAS],
                           "prob_borde_cortado": PROB_BORDE_CORTADO, "tope_preguntas_train": TOPE_PREGUNTAS,
                           "presupuesto_train": int(PRESUPUESTO_TRAIN * escala), "pesos": PESOS},
                "corpus": {}, "avisos": []}
    elegidas = []
    for c in corpora:
        d = todas[todas["corpus"] == c]
        pool = d[d["split"] == "train"]
        train = elegir_train(pool, PESOS[c] * PRESUPUESTO_TRAIN * escala, rng)
        elegidas += [train, d[d["split"] != "train"]]
        m = {"pool_train": resumen(pool), "train": resumen(train)}
        for s in ("val", "test"):
            m[s] = resumen(d[d["split"] == s])
            if m[s]["preguntas"] < MIN_PREGUNTAS_EVAL:
                manifest["avisos"].append(f"{c}: solo {m[s]['preguntas']} preguntas en {s}")
        m["duplicados_sacados"] = {s: int(sacadas.get((c, s), 0)) for s in SPLITS}
        manifest["corpus"][c] = m
        print(f"  {c}: train {m['train']['palabras']:,} palabras ({m['pool_train']['pct_ventanas_con_pregunta']} % "
              f"-> {m['train']['pct_ventanas_con_pregunta']} % con pregunta) · val {m['val']['palabras']:,} · "
              f"test {m['test']['palabras']:,}", flush=True)

    final = pd.concat(elegidas, ignore_index=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        d = final[final["split"] == s].sample(frac=1, random_state=rng.randrange(2**32)).reset_index(drop=True)
        d.to_parquet(SALIDA / f"{s}.parquet", index=False)
        manifest[s] = resumen(d)
    (SALIDA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for a in manifest["avisos"]:
        print(f"AVISO: {a}")
    print(f"Listo en {time.time() - t0:.0f}s: " +
          " · ".join(f"{s} {manifest[s]['ventanas']:,} ventanas / {manifest[s]['palabras']:,} palabras" for s in SPLITS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="*", default=list(PESOS))
    ap.add_argument("--escala", type=float, default=1.0)
    ap.add_argument("--procesos", type=int, default=4)
    args = ap.parse_args()
    main(args.corpus, args.escala, args.procesos)
