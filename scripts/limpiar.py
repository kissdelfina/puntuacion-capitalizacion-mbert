"""Nivel 1 del dataset: texto limpio partido en oraciones, un documento por línea (JSONL).

    python scripts/limpiar.py                      # todos los corpus
    python scripts/limpiar.py --corpus TED ln      # algunos
    python scripts/limpiar.py --escala 0.01        # prueba rápida (1 % del tamaño)

Salida en data/processed/limpio/:
    {corpus}.jsonl  -> {"doc_id", "corpus", "grupo", "oraciones": [...]}
                       `grupo` es la unidad de división train/val/test (ver docs/plan_datos.md)
    resumen_{corpus}.json -> conteos (documentos, oraciones, palabras, descartes por paso)
    os_bloques.tsv  -> índice de bloques de OpenSubtitles (offset, huellas, ya vistas, conservado), de la pasada
                       previa de duplicados; si ya existe para el mismo archivo crudo se reusa

Los archivos de data/raw/ se leen en streaming o por posiciones al azar; nunca se cargan enteros ni se modifican.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import filtros as F  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
SALIDA = RAIZ / "data" / "processed" / "limpio"

SEED = 42
PRESUPUESTO_TRAIN = 25_000_000   # palabras de train
FRACCION_TRAIN = 0.7             # división 70/15/15 (por grupo, en armar_instancias.py)
POOL = 2.0                       # se limpia el doble de lo necesario, para poder estratificar las ventanas
# TED se usa entero y no llega al 10 % (70 % de 2,38 M = ~1,67 M de palabras de train de 25 M): lo que falta va a
# OpenSubtitles, que es la otra fuente de preguntas.
PESOS = {"OpenSubtitles": 0.383, "ln": 0.15, "all_wikis": 0.15, "TED": 0.067,
         "Europarl": 0.10, "GlobalVoices": 0.10, "NewsCommentary": 0.05}
ARCHIVOS = {"OpenSubtitles": "OpenSubtitles2018.txt", "ln": "ln.txt", "all_wikis": "all_wikis.txt",
            "TED": "TED.txt", "Europarl": "Europarl.txt", "GlobalVoices": "GlobalVoices.txt",
            "NewsCommentary": "NewsCommentary11.txt"}

SLOT = 1 << 20                   # 1 MB: unidad de muestreo de all_wikis y de división en los corpus grandes
LINEAS_POR_BLOQUE_OS = 1000
MUESTREO_HUELLAS_OS = 8          # se guarda 1 de cada 8 huellas (hash % 8 == 0)
SLOTS_POR_GRUPO_OS = 20          # grupo de división de OpenSubtitles: 20 MB seguidos (~600 mil líneas)
LINEAS_POR_SLOT_WIKI = 1500
MAX_LINEAS_DOC = 1000            # documentos más largos se parten en varios (con el mismo grupo: no cambia la división)
MIN_PALABRAS_DOC = 10
UMBRAL_DUP_OS = 0.5
LN_MIN_REPETICIONES = 20         # un párrafo idéntico en 20+ artículos de ln es texto fijo


def palabras_objetivo(corpus, escala):
    return int(PESOS[corpus] * PRESUPUESTO_TRAIN / FRACCION_TRAIN * POOL * escala)


# ---------------------------------------------------------------------------------------------
# Documentos crudos: cada generador devuelve (doc_id, grupo, lista de líneas crudas)
# ---------------------------------------------------------------------------------------------
def partir_largos(doc_id, grupo, lineas):
    if len(lineas) <= MAX_LINEAS_DOC:
        yield doc_id, grupo, lineas
        return
    for k in range(0, len(lineas), MAX_LINEAS_DOC):
        yield f"{doc_id}-{k // MAX_LINEAS_DOC}", grupo, lineas[k:k + MAX_LINEAS_DOC]


def docs_ted(ruta):
    """Cada charla empieza con su URL, seguida de 4 líneas de metadatos (resumen, tags, número, título)."""
    actual, n = None, 0
    with open(ruta, encoding="utf-8") as f:
        lineas = (l.rstrip("\n") for l in f)
        for l in lineas:
            if l.startswith(("http://", "https://")):
                if actual:
                    yield from partir_largos(f"ted-{n:05d}", f"ted-{n:05d}", actual)
                n += 1
                actual = []
                for _ in range(4):
                    next(lineas, None)
            elif actual is not None:
                actual.append(l)
    if actual:
        yield from partir_largos(f"ted-{n:05d}", f"ted-{n:05d}", actual)


def filas_ln(ruta):
    """CSV (índice, fecha, título, texto); cada fila es un artículo y los párrafos están separados por ' | '."""
    csv.field_size_limit(1 << 30)
    with open(ruta, encoding="utf-8", newline="") as f:
        filas = csv.reader(f)
        next(filas)
        for n, fila in enumerate(filas):
            if len(fila) == 4 and fila[3]:
                yield n, fila[2], [p.strip() for p in fila[3].split(" | ")]


def ln_parrafos_repetidos(ruta, minimo):
    """Párrafos idénticos que aparecen en `minimo` artículos o más: texto fijo (firmas, publicidad, pies)."""
    c = Counter(p for _, _, ps in filas_ln(ruta) for p in set(ps))
    return {p for p, k in c.items() if k >= minimo}


def docs_ln(ruta, reg):
    """Saca los artículos de plantilla (quiniela, lotería, horóscopo, remates de hacienda con listas de
    consignatarios '... y Cía.') y los párrafos de texto fijo. Saca encabezados de lugar y guiones de diálogo."""
    repetidos = ln_parrafos_repetidos(ruta, LN_MIN_REPETICIONES)
    (SALIDA / "ln_parrafos_repetidos.txt").write_text("\n".join(sorted(repetidos)), encoding="utf-8")
    for n, titulo, parrafos in filas_ln(ruta):
        if F.LN_TITULO_PLANTILLA.search(titulo) or sum("y Cía." in p for p in parrafos) >= 3:
            reg["descartes"]["(artículo de plantilla, en todo ln)"] += 1
            continue
        reg["descartes"]["(párrafo de texto fijo, en todo ln)"] += sum(p in repetidos for p in parrafos)
        yield f"ln-{n:06d}", f"ln-{n:06d}", [F.os_guiones(F.ln_encabezado_lugar(p))
                                             for p in parrafos if p not in repetidos]


def docs_por_titulos(ruta, prefijo):
    """Europarl, GlobalVoices, NewsCommentary: una línea sin signo de cierre (título) empieza un documento nuevo."""
    actual, n = [], 0
    with open(ruta, encoding="utf-8") as f:
        for l in f:
            l = l.rstrip("\n")
            if F.termina_en_cierre(l.strip()) is None and actual:
                yield from partir_largos(f"{prefijo}-{n:06d}", f"{prefijo}-{n:06d}", actual)
                actual, n = [], n + 1
            actual.append(l)
    if actual:
        yield from partir_largos(f"{prefijo}-{n:06d}", f"{prefijo}-{n:06d}", actual)


def slots_al_azar(ruta, rng):
    slots = list(range(os.path.getsize(ruta) // SLOT))
    rng.shuffle(slots)
    return slots


def docs_wikis(ruta, rng):
    """all_wikis por slots de 1 MB al azar: se arranca en la primera línea vacía del slot y se leen ~1500 líneas,
    cortando documentos en las líneas vacías."""
    with open(ruta, "rb") as f:
        for slot in slots_al_azar(ruta, rng):
            f.seek(slot * SLOT)
            f.readline()
            while (b := f.readline()) and b.strip():   # hasta el próximo límite de documento
                pass
            actual, k = [], 0
            for _ in range(LINEAS_POR_SLOT_WIKI):
                b = f.readline()
                if not b:
                    break
                l = b.decode("utf-8", "replace").rstrip("\r\n")
                if l.strip():
                    actual.append(l)
                elif actual:
                    yield from partir_largos(f"wiki-s{slot}-{k}", f"wiki-s{slot}", actual)
                    actual, k = [], k + 1
            # el último documento queda incompleto: se descarta para no cortar a la mitad


_NO_LETRA = re.compile(r"[^a-záéíóúüñ ]")


def huella(linea):
    """Hash de una línea 'distintiva' (>= 25 caracteres normalizados: minúsculas, letras y espacios), o None.
    Solo se guarda 1 de cada MUESTREO_HUELLAS_OS (hash % 8 == 0): alcanza para decidir el bloque y ocupa 8 veces menos."""
    if len(linea) < 25:
        return None
    s = " ".join(_NO_LETRA.sub("", linea.lower()).split())
    if len(s) < 25:
        return None
    h = zlib.crc32(s.encode())
    return h if h % MUESTREO_HUELLAS_OS == 0 else None


def os_indice_bloques(ruta):
    """Pasada previa por OpenSubtitles entero, en orden y en streaming: lo parte en bloques de 1000 líneas y descarta
    un bloque si más del 50 % de sus huellas ya aparecieron en un bloque anterior (otra versión de la misma película).
    Devuelve [(offset en bytes, huellas, ya vistas, conservado)] y lo guarda en os_bloques.tsv para no repetirlo."""
    cache, cabecera = SALIDA / "os_bloques.tsv", f"# {ruta.name} {os.path.getsize(ruta)}"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            if f.readline().rstrip("\n") == cabecera:
                next(f)
                return [tuple(map(int, l.split("\t"))) for l in f]
    vistos, bloques, t0 = set(), [], time.time()

    def cerrar(offset, hs):
        n_vistas = sum(h in vistos for h in hs)
        conservado = not (hs and n_vistas / len(hs) > UMBRAL_DUP_OS)
        if conservado:
            vistos.update(hs)
        bloques.append((offset, len(hs), n_vistas, int(conservado)))

    with open(ruta, "rb") as f:
        offset, inicio, n, hs, proximo_aviso = 0, 0, 0, [], 1 << 30
        for b in f:
            if (h := huella(b.decode("utf-8", "replace"))) is not None:
                hs.append(h)
            offset += len(b)
            n += 1
            if n == LINEAS_POR_BLOQUE_OS:
                cerrar(inicio, hs)
                inicio, n, hs = offset, 0, []
            if offset >= proximo_aviso:
                descartados = sum(not c for *_, c in bloques)
                print(f"  dedup OpenSubtitles: {offset / 1e9:.1f} GB, {len(bloques):,} bloques, "
                      f"{descartados:,} descartados ({time.time() - t0:.0f}s)", flush=True)
                proximo_aviso += 1 << 30
        if n:
            cerrar(inicio, hs)
    with open(cache, "w", encoding="utf-8") as f:
        f.write(cabecera + "\noffset\thuellas\tvistas\tconservado\n")
        f.writelines("\t".join(map(str, b)) + "\n" for b in bloques)
    return bloques


def docs_os(ruta, rng, reg):
    """OpenSubtitles: bloques de 1000 líneas al azar entre los que pasaron la pasada de duplicados
    (`os_indice_bloques`). El bloque se corta en documentos en cada línea de créditos (cambio probable de película).
    El grupo de división son 20 slots de 1 MB seguidos, para que las versiones cercanas de una película caigan juntas."""
    SALIDA.mkdir(parents=True, exist_ok=True)
    bloques = os_indice_bloques(ruta)
    reg["os_bloques_total"] = len(bloques)
    reg["os_bloques_duplicados"] = sum(not c for *_, c in bloques)
    conservados = [(i, offset) for i, (offset, *_, c) in enumerate(bloques) if c]
    rng.shuffle(conservados)
    with open(ruta, "rb") as f:
        for i, offset in conservados:
            f.seek(offset)
            lineas = [f.readline().decode("utf-8", "replace").rstrip("\r\n") for _ in range(LINEAS_POR_BLOQUE_OS)]
            grupo = f"os-g{offset // SLOT // SLOTS_POR_GRUPO_OS}"
            actual, k = [], 0
            for l in lineas:
                if F._CREDITOS.search(l):
                    if actual:
                        yield f"os-b{i}-{k}", grupo, actual
                        actual, k = [], k + 1
                else:
                    actual.append(l)
            if actual:
                yield f"os-b{i}-{k}", grupo, actual


# ---------------------------------------------------------------------------------------------
# Limpieza de un documento
# ---------------------------------------------------------------------------------------------
def limpiar_prosa(lineas, reg):
    oraciones = []
    for l in lineas:
        if not l.strip():
            continue
        reg["lineas_entrada"] += 1
        r, _, descarte = F.aplicar(l, F.PASOS_PROSA)
        if r is None:
            reg["descartes"][descarte] += 1
        else:
            reg["lineas_salida"] += 1
            oraciones += F.partir_oraciones(r)
    return solo_con_letras(oraciones, reg)


def solo_con_letras(oraciones, reg):
    """Saca oraciones sin letras ('.', '1.', '2005.') que quedan al partir las líneas."""
    out = [o for o in oraciones if F.tiene_letras(o)]
    reg["descartes"]["(oración sin letras)"] += len(oraciones) - len(out)
    return out


def limpiar_os(lineas, reg):
    reg["lineas_entrada"] += len(lineas)
    finales, registro, _ = F.limpiar_bloque_os(lineas)
    for *_, descarte in registro:
        if descarte:
            reg["descartes"][descarte] += 1
    reg["lineas_salida"] += len(finales)
    return solo_con_letras([o for l in finales for o in F.partir_oraciones(l)], reg)


# ---------------------------------------------------------------------------------------------
def procesar(corpus, escala):
    ruta = RAW / ARCHIVOS[corpus]
    rng = random.Random(f"{SEED}-{corpus}")
    objetivo = palabras_objetivo(corpus, escala)
    reg = {"lineas_entrada": 0, "lineas_salida": 0, "descartes": Counter()}

    if corpus == "OpenSubtitles":
        docs, limpiar, p = docs_os(ruta, rng, reg), limpiar_os, 1.0
    elif corpus == "all_wikis":
        docs, limpiar, p = docs_wikis(ruta, rng), limpiar_prosa, 1.0
    else:
        # corpus que se recorren enteros: cada documento entra con probabilidad p (muestra pareja de todo el archivo)
        with open(ruta, "rb") as f:
            muestra = f.read(4 << 20)
        palabras_est = len(muestra.split()) * os.path.getsize(ruta) / len(muestra)
        p = min(1.0, 1.1 * objetivo / palabras_est)
        docs = {"TED": lambda: docs_ted(ruta), "ln": lambda: docs_ln(ruta, reg),
                "Europarl": lambda: docs_por_titulos(ruta, "europarl"),
                "GlobalVoices": lambda: docs_por_titulos(ruta, "gv"),
                "NewsCommentary": lambda: docs_por_titulos(ruta, "nc")}[corpus]()
        limpiar = limpiar_prosa

    t0, n_docs, n_or, n_pal = time.time(), 0, 0, 0
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / f"{corpus}.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as out:
        for doc_id, grupo, lineas in docs:
            if n_pal >= objetivo:
                break
            if p < 1.0 and rng.random() >= p:
                continue
            oraciones = limpiar(lineas, reg)
            pal = sum(len(o.split()) for o in oraciones)
            if pal < MIN_PALABRAS_DOC:
                reg["descartes"]["(documento muy corto)"] += 1
                continue
            out.write(json.dumps({"doc_id": doc_id, "corpus": corpus, "grupo": grupo, "oraciones": oraciones},
                                 ensure_ascii=False) + "\n")
            n_docs, n_or, n_pal = n_docs + 1, n_or + len(oraciones), n_pal + pal
            if n_docs % 2000 == 0:
                print(f"  {corpus}: {n_docs:,} docs, {n_pal:,} / {objetivo:,} palabras ({time.time() - t0:.0f}s)",
                      flush=True)
    tmp.replace(SALIDA / f"{corpus}.jsonl")

    resumen = {"objetivo_palabras": objetivo, "palabras": n_pal, "documentos": n_docs, "oraciones": n_or,
               "palabras_por_oracion": round(n_pal / max(n_or, 1), 2),
               "lineas_entrada": reg["lineas_entrada"], "lineas_salida": reg["lineas_salida"],
               "descartes": dict(reg["descartes"].most_common()),
               "os_bloques_total": reg.get("os_bloques_total"),
               "os_bloques_duplicados": reg.get("os_bloques_duplicados"),
               "prob_documento": round(p, 4), "segundos": round(time.time() - t0), "escala": escala}
    print(f"{corpus}: {n_docs:,} docs, {n_or:,} oraciones, {n_pal:,} palabras en {resumen['segundos']}s", flush=True)
    return resumen


def guardar_resumen(corpus, resumen):
    ruta = SALIDA / f"resumen_{corpus}.json"   # uno por corpus: se pueden correr en paralelo
    ruta.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="*", default=list(PESOS))
    ap.add_argument("--escala", type=float, default=1.0)
    args = ap.parse_args()
    for c in args.corpus:
        guardar_resumen(c, procesar(c, args.escala))
