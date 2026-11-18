# Random Forest de a.i (promedio de embeddings) y a.ii (atributos a mano), un clasificador por tarea. Ejemplos:
#   uv run python scripts/rf.py --modelo a.ii --nombre A2hp_forma_tokens --atributos completo --barrido --analisis
#   uv run python scripts/rf.py --modelo a.i --nombre embeddings_hp --barrido
# Sin --barrido usa la configuración BASE. Se evalúa en el conjunto común de val.
import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay

from tp2 import barrido_rf
from tp2 import metricas as M
from tp2.rf import RAIZ, RESULTADOS, SEED, cargar, log

FIGURAS = RAIZ / "docs" / "figuras"
BASE = {"n_estimators": 100, "max_depth": 20, "min_samples_split": 5, "random_state": SEED, "n_jobs": -1}
TAMANIOS_CURVA = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000]
COLORES = ["#2a78d6", "#eb6834", "#1baf7a"]


def entrenar(params_por_tarea, Xtr, ytr, Xva):
    modelos, tiempos = {}, {}
    pred = np.empty((len(Xva), 3), dtype=np.int8)
    for k, tarea in enumerate(M.TAREAS):
        t0 = time.time()
        modelos[tarea] = RandomForestClassifier(**params_por_tarea[tarea]).fit(Xtr, ytr[:, k])
        pred[:, k] = modelos[tarea].predict(Xva)
        tiempos[tarea] = round(time.time() - t0, 1)
        log(f"{tarea}: {tiempos[tarea]:.0f} s")
    return modelos, pred, tiempos


# los mismos reportes que guarda scripts/rnn.py
def guardar(d, verdad, pred, meta, config):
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


def figura(nombre_archivo):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURAS / nombre_archivo, dpi=130)
    plt.close()


def confusion(prefijo, verdad, pred, f1):
    _, ejes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (tarea, clases) in zip(ejes, M.CLASES.items()):
        k = M.TAREAS.index(tarea)
        ConfusionMatrixDisplay.from_predictions(verdad[:, k], pred[:, k], labels=range(len(clases)),
                                                display_labels=clases, cmap="Blues", normalize="true", ax=ax,
                                                colorbar=False, values_format=".2f")
        ax.set_title(f"{M.NOMBRE_TAREA[tarea]}\nF1 macro {f1[tarea]:.4f}")
        ax.set_xlabel("predicción"); ax.set_ylabel("verdad")
    figura(f"{prefijo}_confusion.png")


# importancia por permutación: cuánto cae el F1 macro al desordenar cada atributo (la de impureza de sklearn
# infla los atributos con muchos valores distintos)
def importancias(d, prefijo, modelos, Xva, yva):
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


# curva de aprendizaje: train ya viene mezclado de armar_rf.py, así que alcanza con tomar los primeros n
def curva(d, prefijo, params_por_tarea, f1_final, Xtr, ytr, Xva, yva, titulo):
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
    eje.set_title(f"Curva de aprendizaje, {titulo}"); eje.grid(alpha=0.3)
    figura(f"{prefijo}_curva.png")


def errores(d, meta, pred):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, choices=["a.i", "a.ii"])
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--atributos", default="completo", choices=["forma", "completo"], help="completo suma n_tokens")
    ap.add_argument("--mayoritaria", action="store_true", help="línea base")
    ap.add_argument("--barrido", action="store_true")
    ap.add_argument("--analisis", action="store_true", help="figuras, curva, errores e importancias")
    ap.add_argument("--notas", default="")
    a = ap.parse_args()

    d = RESULTADOS[a.modelo] / a.nombre
    prefijo = f"rf_{a.modelo.replace('.', '')}_{a.nombre}"
    log(f"RF {a.modelo} {a.nombre}: cargando datos")
    (Xtr, ytr, _), (Xva, yva, metava) = (v for v in cargar(a.modelo, a.atributos).values())
    entrada = "promedio de embeddings de mBERT (768)" if a.modelo == "a.i" else list(Xtr.columns)
    config = {"modelo": a.modelo, "corrida": a.nombre, "entrada": entrada, "palabras_train": len(ytr),
              "palabras_val": len(yva), "notas": a.notas}
    log(f"train {Xtr.shape}, val {Xva.shape}")

    if a.mayoritaria:
        pred = np.tile([np.bincount(ytr[:, k]).argmax() for k in range(3)], (len(yva), 1)).astype(np.int8)
        f1 = guardar(d, yva, pred, metava, {**config, "entrada": "ninguna (clase mayoritaria de train)"})
        log("F1 en val: " + ", ".join(f"{t} {f1[t]:.4f}" for t in M.TAREAS + ["promedio"]))
        return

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
    log("F1 en val: " + ", ".join(f"{t} {f1[t]:.4f}" for t in M.TAREAS + ["promedio"]))
    log("\n" + M.reporte(yva, pred))
    M.registrar(f"RF {a.modelo} {a.nombre}", f1, split="val", palabras_train=len(ytr), notebook="scripts/rf.py",
                notas=a.notas)

    if a.analisis:
        confusion(prefijo, yva, pred, f1)
        errores(d, metava, pred)
        if a.modelo == "a.ii":  # en a.i son 768 columnas sin nombre y tarda muchísimo
            importancias(d, prefijo, modelos, Xva, yva)
        del modelos
        curva(d, prefijo, params, f1, Xtr, ytr, Xva, yva, f"{a.modelo} {a.nombre}")
    log(f"listo → {d.relative_to(RAIZ)}/")


if __name__ == "__main__":
    main()
