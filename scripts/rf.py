"""Random Forest de los modelos clásicos no secuenciales (a.i y a.ii): tres clasificadores independientes, uno por
tarea (ini, fin, cap), sobre una fila por palabra y sin vecinos (ver docs/plan_RF_ai.md y docs/plan_RF_aii.md).

    a.i  — entrada: promedio de los embeddings de mBERT de los subtokens de la palabra (768 columnas)
    a.ii — entrada: atributos a mano de scripts/atributos.py (10 de forma, + n_tokens con --atributos completo)

    uv run python scripts/rf.py --modelo a.ii --nombre A0_mayoritaria --mayoritaria
    uv run python scripts/rf.py --modelo a.ii --nombre A2_forma_tokens --atributos completo --analisis
    uv run python scripts/rf.py --modelo a.ii --nombre A2hp_forma_tokens --atributos completo --barrido --analisis
    uv run python scripts/rf.py --modelo a.i --nombre embeddings_hp --barrido
    (todas las corridas de los dos modelos las corre en cadena scripts/correr_rf.py)

Sin --barrido se usa la configuración base de los dos modelos (100 árboles, max_depth=20, min_samples_split=5). Con
--barrido se busca con el protocolo común de scripts/barrido_rf.py (21 candidatos en 100 mil palabras; los 3 mejores
de cada tarea más la base, con todo train) y se usa el ganador de cada tarea.

Entrada: data/processed/rf/{train,val}_{y.npy,palabras.parquet} y, para a.i, {train,val}_X_emb.npy
(scripts/armar_rf.py). Predicción = argmax, sin corregir priors (convención de scripts/metricas.py).
Salida (resultados/rf_ai/ o resultados/rf_aii/, según --modelo):
    {nombre}/config.json                   hiperparámetros (por tarea si hubo barrido), tiempos y F1
    {nombre}/{f1_por_clase,por_corpus}.csv, confusion.json, reporte.txt   en el conjunto común de val
    {nombre}/barrido.csv                   con --barrido: F1 en val de cada candidato, tarea y etapa (se retoma)
    {nombre}/importancias.csv              con --analisis, solo a.ii: caída del F1 macro al permutar cada atributo
    {nombre}/curva.csv                     con --analisis: F1 en val al entrenar con 10 mil … 500 mil palabras
    {nombre}/errores.txt                   con --analisis: qué palabras se equivoca
    docs/figuras/rf_{ai,aii}_{nombre}_{confusion,importancias,curva}.png   con --analisis
    resultados/modelos.csv                 una fila "RF {modelo} {nombre}" (metricas.registrar)

El test no se toca: la pasada de test se hace una sola vez, al final y para los cuatro modelos a la vez.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import atributos as A  # noqa: E402
import barrido_rf  # noqa: E402
import metricas as M  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RF = RAIZ / "data" / "processed" / "rf"
FIGURAS = RAIZ / "docs" / "figuras"
RESULTADOS = {"a.i": RAIZ / "resultados" / "rf_ai", "a.ii": RAIZ / "resultados" / "rf_aii"}
SEED = 2026
BASE = {"n_estimators": 100, "max_depth": 20, "min_samples_split": 5, "random_state": SEED, "n_jobs": -1}
TAMANIOS_CURVA = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000]
COLORES = ["#2a78d6", "#eb6834", "#1baf7a"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- datos

def cargar(modelo, columnas):
    """X, y y metadatos de train y val. X es un DataFrame en a.ii (nombres de atributos) y un array en a.i."""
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


# ---------------------------------------------------------------- entrenamiento

def entrenar(params_por_tarea, Xtr, ytr, Xva):
    """Un Random Forest por tarea. Devuelve los modelos, las predicciones (N, 3) y los segundos de cada uno."""
    modelos, tiempos = {}, {}
    pred = np.empty((len(Xva), 3), dtype=np.int8)
    for k, tarea in enumerate(M.TAREAS):
        t0 = time.time()
        modelos[tarea] = RandomForestClassifier(**params_por_tarea[tarea]).fit(Xtr, ytr[:, k])
        pred[:, k] = modelos[tarea].predict(Xva)
        tiempos[tarea] = round(time.time() - t0, 1)
        log(f"{tarea}: {tiempos[tarea]:.0f} s")
    return modelos, pred, tiempos


def guardar(d, verdad, pred, meta, config):
    """Lo mismo que guarda scripts/rnn.py para la RNN, en el conjunto común de val."""
    d.mkdir(parents=True, exist_ok=True)
    f1 = M.f1_tareas(verdad, pred)
    (d / "config.json").write_text(json.dumps({**config, "f1": f1}, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "reporte.txt").write_text(M.reporte(verdad, pred), encoding="utf-8")
    M.f1_por_clase(verdad, pred).to_csv(d / "f1_por_clase.csv")
    M.por_grupo(verdad, pred, meta["corpus"]).to_csv(d / "por_corpus.csv")
    (d / "confusion.json").write_text(
        json.dumps({t: m.tolist() for t, m in M.matrices_confusion(verdad, pred).items()}, indent=2),
        encoding="utf-8")
    return f1


# ---------------------------------------------------------------- análisis

def figura(nombre_archivo):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURAS / nombre_archivo, dpi=130)
    plt.close()


def confusion(prefijo, verdad, pred, f1):
    fig, ejes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (tarea, clases) in zip(ejes, M.CLASES.items()):
        k = M.TAREAS.index(tarea)
        ConfusionMatrixDisplay.from_predictions(verdad[:, k], pred[:, k], labels=range(len(clases)),
                                                display_labels=clases, cmap="Blues", normalize="true", ax=ax,
                                                colorbar=False, values_format=".2f")
        ax.set_title(f"{M.NOMBRE_TAREA[tarea]}\nF1 macro {f1[tarea]:.4f}")
        ax.set_xlabel("predicción"); ax.set_ylabel("verdad")
    figura(f"{prefijo}_confusion.png")


def importancias(d, prefijo, modelos, Xva, yva):
    """Importancia por permutación sobre una muestra de val: cuánto cae el F1 macro al desordenar cada atributo.
    Más honesta que la de impureza de sklearn, que infla los atributos con muchos valores distintos."""
    sub = np.random.default_rng(SEED).choice(len(yva), 40_000, replace=False)
    Xsub = Xva.iloc[sub]
    imp = {}
    for k, tarea in enumerate(M.TAREAS):
        r = permutation_importance(modelos[tarea], Xsub, yva[sub, k], scoring="f1_macro", n_repeats=5,
                                   random_state=SEED, n_jobs=-1)
        imp[tarea] = pd.Series(r.importances_mean, index=Xsub.columns)
    imp = pd.DataFrame(imp)
    imp.round(4).to_csv(d / "importancias.csv")
    log("importancia por permutación (caída del F1 macro):\n" + imp.round(4).to_string())
    imp.loc[imp.max(axis=1).sort_values().index].plot(kind="barh", figsize=(9, 5.5), color=COLORES)
    plt.title("Importancia por permutación (caída del F1 macro)"); plt.xlabel("caída del F1 macro")
    plt.grid(axis="x", alpha=0.3)
    figura(f"{prefijo}_importancias.png")


def curva(d, prefijo, params_por_tarea, f1_final, Xtr, ytr, Xva, yva, titulo):
    """F1 en val al entrenar con prefijos de train (armar_rf.py deja train mezclado: cualquier prefijo es
    representativo). Con los mismos hiperparámetros de la corrida."""
    filas = {}
    for n in TAMANIOS_CURVA:
        if n >= len(ytr):
            filas[n] = {t: f1_final[t] for t in M.TAREAS}
            continue
        Xn = Xtr.iloc[:n] if isinstance(Xtr, pd.DataFrame) else Xtr[:n]
        filas[n] = {}
        for k, tarea in enumerate(M.TAREAS):
            rf = RandomForestClassifier(**params_por_tarea[tarea]).fit(Xn, ytr[:n, k])
            filas[n][tarea] = M.f1_tarea(yva[:, k], rf.predict(Xva), tarea)
        log(f"curva: N = {n:,} listo")
    tabla = pd.DataFrame(filas).T
    tabla.index.name = "palabras_train"
    tabla.round(4).to_csv(d / "curva.csv")
    log("curva de aprendizaje:\n" + tabla.round(4).to_string())
    eje = tabla.plot(figsize=(8, 4.5), marker="o", color=COLORES)
    eje.set_xscale("log"); eje.set_xlabel("palabras de entrenamiento"); eje.set_ylabel("F1 macro")
    eje.set_title(f"Curva de aprendizaje · {titulo}"); eje.grid(alpha=0.3)
    figura(f"{prefijo}_curva.png")


def errores(d, meta, pred):
    """Cruza las predicciones con la palabra real, para ver qué se equivoca y no solo cuánto."""
    e = meta.copy()
    e[["pred_ini", "pred_fin", "pred_cap"]] = pred
    cols = ["palabra", "n_tokens", "cap", "pred_cap"]
    partes = [
        ("Palabras donde más se predice '¿' sin que lo lleve (falsos positivos)",
         e[(e.ini == 0) & (e.pred_ini == 1)]["palabra"].value_counts().head(15)),
        ("Palabras que llevan '¿' y el modelo acierta más seguido",
         e[(e.ini == 1) & (e.pred_ini == 1)]["palabra"].value_counts().head(15)),
        ("Palabras que llevan '¿' y el modelo no ve",
         e[(e.ini == 1) & (e.pred_ini == 0)]["palabra"].value_counts().head(15)),
        ("Palabras que cierran oración ('.') más veces sin que el modelo lo prediga",
         e[(e.fin == 2) & (e.pred_fin != 2)]["palabra"].value_counts().head(15)),
        ("Capitalización mixta (cap 2) real contra predicha", e[e.cap == 2][cols].head(15)),
        ("Todo mayúsculas (cap 3) real contra predicha", e[e.cap == 3][cols].head(15)),
    ]
    texto = "\n\n".join(f"== {t}\n{x.to_string(index=isinstance(x, pd.Series))}" for t, x in partes)
    (d / "errores.txt").write_text(texto + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=["a.i", "a.ii"])
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--atributos", default="completo", choices=["forma", "completo"],
                    help="a.ii: 10 atributos de forma, o 11 con n_tokens (el modelo reportado)")
    ap.add_argument("--mayoritaria", action="store_true", help="línea base: la clase mayoritaria de train")
    ap.add_argument("--barrido", action="store_true", help="búsqueda de hiperparámetros (scripts/barrido_rf.py)")
    ap.add_argument("--analisis", action="store_true",
                    help="figuras, curva de aprendizaje, errores e importancia por permutación (a.ii)")
    ap.add_argument("--notas", default="")
    a = ap.parse_args()

    d = RESULTADOS[a.modelo] / a.nombre
    prefijo = f"rf_{a.modelo.replace('.', '')}_{a.nombre}"
    log(f"RF {a.modelo} {a.nombre}: cargando datos")
    (Xtr, ytr, _), (Xva, yva, metava) = (v for v in cargar(a.modelo, a.atributos).values())
    entrada = ("promedio de embeddings de mBERT (768)" if a.modelo == "a.i"
               else list(Xtr.columns))
    config = {"modelo": a.modelo, "corrida": a.nombre, "entrada": entrada, "palabras_train": len(ytr),
              "palabras_val": len(yva), "notas": a.notas}
    log(f"train {Xtr.shape} · val {Xva.shape}")

    if a.mayoritaria:
        pred = np.tile([np.bincount(ytr[:, k]).argmax() for k in range(3)], (len(yva), 1)).astype(np.int8)
        f1 = guardar(d, yva, pred, metava, {**config, "entrada": "ninguna (clase mayoritaria de train)"})
        log("F1 en val: " + " · ".join(f"{t} {f1[t]:.4f}" for t in M.TAREAS + ["promedio"]))
        return   # el piso, no es un modelo: no va a modelos.csv

    if a.barrido:
        niveles = barrido_rf.MAX_FEATURES_EMB if a.modelo == "a.i" else barrido_rf.MAX_FEATURES_ATRIB
        log(f"búsqueda de hiperparámetros: {len(barrido_rf.candidatos())} candidatos en dos etapas")
        tabla, ganadores, modelos, pred = barrido_rf.barrer(Xtr, ytr, Xva, yva, niveles, archivo=d / "barrido.csv")
        params = {t: barrido_rf.parametros_sklearn(c, niveles) for t, c in ganadores.items()}
        log("candidatos (F1 en val; etapa 1 con "
            f"{barrido_rf.N_BUSQUEDA:,} palabras, (2) con todo train):\n" + barrido_rf.resumen(tabla).to_string())
        config["busqueda"] = barrido_rf.descripcion(niveles)
        config["candidato_ganador"] = {t: barrido_rf.candidatos().index(c) for t, c in ganadores.items()}
        etapa2 = tabla[tabla["etapa"] == 2]
        tiempos = {t: float(etapa2[(etapa2.tarea == t) & (etapa2.candidato == config["candidato_ganador"][t])]
                            ["segundos"].iloc[0]) for t in M.TAREAS}
    else:
        params = {t: dict(BASE) for t in M.TAREAS}
    config["parametros_por_tarea"] = {t: {k: v for k, v in p.items() if k != "n_jobs"} for t, p in params.items()}
    for t, p in config["parametros_por_tarea"].items():
        log(f"{t}: {p}")

    if not a.barrido:
        log(f"entrenando con {len(ytr):,} palabras")
        modelos, pred, tiempos = entrenar(params, Xtr, ytr, Xva)
    f1 = guardar(d, yva, pred, metava, {**config, "tiempos_entrenamiento_s": tiempos})
    log("F1 en val: " + " · ".join(f"{t} {f1[t]:.4f}" for t in M.TAREAS + ["promedio"]))
    log("\n" + M.reporte(yva, pred))
    M.registrar(f"RF {a.modelo} {a.nombre}", f1, split="val", palabras_train=len(ytr), notebook="scripts/rf.py",
                notas=a.notas)

    if a.analisis:
        confusion(prefijo, yva, pred, f1)
        errores(d, metava, pred)
        if a.modelo == "a.ii":   # con 768 dimensiones anónimas no se puede leer; y cuesta 70 veces más
            importancias(d, prefijo, modelos, Xva, yva)
        del modelos
        curva(d, prefijo, params, f1, Xtr, ytr, Xva, yva, f"{a.modelo} {a.nombre}")
    log(f"listo → {d.relative_to(RAIZ)}/")


if __name__ == "__main__":
    main()
