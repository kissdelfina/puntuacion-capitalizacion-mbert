# Búsqueda de hiperparámetros de los RF de a.i y a.ii (detalle en docs/barrido_RF.md).
# Etapa 1: la base y 20 candidatos sorteados, con N_BUSQUEDA palabras de train.
# Etapa 2: los N_FINALISTAS mejores de cada tarea y la base, con todo train. Gana el mejor F1 en val.
# Cada evaluación se va guardando en barrido.csv, y si el archivo existe se retoma desde ahí.
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler

from tp2 import metricas

SEED = 2026
N_CANDIDATOS = 20
N_BUSQUEDA = 100_000
N_ARBOLES = 100
N_FINALISTAS = 3

# la configuración sin barrer (nivel 1 de max_features es "sqrt", el default de sklearn)
BASE = {"max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 1, "nivel_max_features": 1,
        "class_weight": None}

ESPACIO = {
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2],
    "min_samples_leaf": [1, 2, 5, 10, 20],
    "nivel_max_features": [0, 1, 2],
    "class_weight": [None, "balanced"],
}

# max_features según la cantidad de columnas: con 768 son 9, 27 y 76; con 11 son 1, 3 y 8
MAX_FEATURES_EMB = ["log2", "sqrt", 0.1]
MAX_FEATURES_ATRIB = [1, "sqrt", 0.8]


def candidatos():
    sorteados = list(ParameterSampler(ESPACIO, n_iter=N_CANDIDATOS, random_state=SEED))
    sorteados = [c for c in sorteados if c != BASE]
    return [dict(BASE)] + sorteados[:N_CANDIDATOS]


def parametros_sklearn(candidato, niveles_max_features):
    p = {k: v for k, v in candidato.items() if k != "nivel_max_features"}
    p["max_features"] = niveles_max_features[candidato["nivel_max_features"]]
    return {**p, "n_estimators": N_ARBOLES, "random_state": SEED, "n_jobs": -1}


def _clave(candidato):
    return json.dumps(candidato, sort_keys=True)


def _leer(archivo):
    if archivo and Path(archivo).exists():
        return pd.read_csv(archivo)
    return pd.DataFrame()


def _evaluar(etapa, i, cand, k, X, y, X_val, y_val, niveles, filas, archivo, log):
    tarea = metricas.TAREAS[k]
    params = parametros_sklearn(cand, niveles)
    t0 = time.time()
    clf = RandomForestClassifier(**params).fit(X, y[:, k])
    f1 = metricas.f1_tarea(y_val[:, k], clf.predict(X_val), tarea)
    fila = {"etapa": etapa, "candidato": i, "tarea": tarea, "palabras_train": len(y), "f1": round(f1, 4),
            "segundos": round(time.time() - t0, 1), **{c: cand[c] for c in ESPACIO},
            "max_features": params["max_features"], "config": _clave(cand)}
    filas.append(fila)
    if archivo:
        Path(archivo).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(filas).to_csv(archivo, index=False)
    log(f"  etapa {etapa} [{i:2d}] {tarea}: F1 {f1:.4f} ({fila['segundos']:.0f} s)  depth={cand['max_depth']} "
        f"leaf={cand['min_samples_leaf']} max_features={params['max_features']} class_weight={cand['class_weight']}")
    return clf


# devuelve la tabla de evaluaciones, el ganador de cada tarea, sus modelos y sus predicciones en val
def barrer(X_train, y_train, X_val, y_val, niveles_max_features, archivo=None, log=print):
    hechas = _leer(archivo)
    ya = set(zip(hechas["etapa"], hechas["candidato"], hechas["tarea"])) if len(hechas) else set()
    filas = hechas.to_dict("records")
    lista = candidatos()

    # etapa 1: todos, con las primeras N_BUSQUEDA palabras
    Xb, yb = X_train[:N_BUSQUEDA], y_train[:N_BUSQUEDA]
    for i, cand in enumerate(lista):
        for k, tarea in enumerate(metricas.TAREAS):
            if (1, i, tarea) not in ya:
                _evaluar(1, i, cand, k, Xb, yb, X_val, y_val, niveles_max_features, filas, archivo, log)

    # etapa 2: los finalistas de cada tarea con todo train; se guarda el modelo del mejor
    tabla = pd.DataFrame(filas)
    ganadores, modelos = {}, {}
    pred = np.empty((len(y_val), 3), dtype=np.int8)
    for k, tarea in enumerate(metricas.TAREAS):
        mejor_f1, mejor = -1.0, None
        for i in finalistas(tabla, tarea):
            hecha = (2, i, tarea) in ya
            if hecha:
                f1 = float(hechas[(hechas.etapa == 2) & (hechas.candidato == i) & (hechas.tarea == tarea)]["f1"].iloc[0])
                clf = None
            else:
                clf = _evaluar(2, i, lista[i], k, X_train, y_train, X_val, y_val, niveles_max_features, filas,
                               archivo, log)
                f1 = filas[-1]["f1"]
            if f1 > mejor_f1:
                mejor_f1, mejor, modelos[tarea] = f1, i, clf
        ganadores[tarea] = lista[mejor]
        if modelos[tarea] is None:  # venía de una corrida anterior, hay que reentrenarlo
            modelos[tarea] = RandomForestClassifier(**parametros_sklearn(lista[mejor], niveles_max_features))
            modelos[tarea].fit(X_train, y_train[:, k])
        pred[:, k] = modelos[tarea].predict(X_val)
        log(f"  {tarea}: gana el candidato {mejor} (F1 {mejor_f1:.4f} con todo train)")
    return pd.DataFrame(filas), ganadores, modelos, pred


# los mejores de la etapa 1 más la base (candidato 0); en un empate gana el de menor índice
def finalistas(tabla, tarea):
    t = tabla[(tabla["etapa"] == 1) & (tabla["tarea"] == tarea)].sort_values(["f1", "candidato"],
                                                                             ascending=[False, True])
    elegidos = list(t["candidato"].iloc[:N_FINALISTAS])
    return sorted(set(elegidos) | {0})


def resumen(tabla):
    params = tabla.drop_duplicates("candidato").set_index("candidato")[
        ["max_depth", "min_samples_leaf", "max_features", "class_weight"]]
    for etapa, sufijo in ((1, ""), (2, " (2)")):
        t = tabla[tabla["etapa"] == etapa]
        if len(t):
            ancha = t.pivot(index="candidato", columns="tarea", values="f1")
            params = params.join(ancha[[c for c in metricas.TAREAS if c in ancha]].add_suffix(sufijo))
    return params.sort_index()


# para el config.json de la corrida
def descripcion(niveles_max_features):
    return {"metodo": "candidatos sorteados (ParameterSampler) + base, en dos etapas, elegidos por F1 macro en val",
            "n_candidatos": len(candidatos()), "palabras_etapa_1": N_BUSQUEDA, "finalistas_por_tarea": N_FINALISTAS,
            "n_estimators": N_ARBOLES,
            "espacio": ESPACIO, "niveles_max_features": niveles_max_features, "semilla": SEED,
            "codigo": "src/tp2/barrido_rf.py"}
