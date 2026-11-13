"""Búsqueda de hiperparámetros de los Random Forest de a.i y a.ii: **única fuente** del protocolo.

Los dos modelos clásicos se barren exactamente igual, para que la comparación entre ellos siga midiendo la
representación (embeddings contra atributos a mano) y no cuál está mejor ajustado:

- **Candidatos**: la configuración base (la de los dos modelos sin barrer) más 20 sorteadas con semilla fija del
  espacio `ESPACIO`. Son las mismas 21 para los dos modelos y para las tres tareas.
- **`max_features`** es lo único que depende del modelo, porque es relativo a la cantidad de columnas: se sortea un
  *nivel* (bajo, medio, alto) y cada modelo lo traduce con su tabla (`MAX_FEATURES_EMB` para las 768 dimensiones de
  a.i, `MAX_FEATURES_ATRIB` para los 10 u 11 atributos de a.ii). El nivel medio es `sqrt` en los dos (el default de
  sklearn, el de la base); bajo y alto son ~1/3 y ~3 veces eso.
- **`n_estimators` no se barre**: más árboles no sobreajustan, solo bajan la varianza. Queda en 100, como en la
  base, así la diferencia contra la base es solo de los hiperparámetros barridos.
- **Entrenamiento de cada candidato**: las primeras `N_BUSQUEDA` palabras de train. `armar_rf.py` deja train
  mezclado, así que cualquier prefijo es representativo (es lo mismo que usa la curva de aprendizaje).
- **Selección**: F1 macro de la tarea (`metricas.f1_tarea`, clases fijas) sobre el conjunto común de val, con
  distribución natural. No se usa CV sobre train porque train está balanceado por la clase más rara: elegiría con
  otra distribución que la que se evalúa. Es lo mismo que hicieron las RNN con la tasa de aprendizaje. El F1 de
  val del elegido queda un poco optimista; el número sin sesgo es el de test, que se corre una sola vez al final.
- **Dos etapas** (la idea de *successive halving*). Etapa 1: los 21 candidatos, entrenados con `N_BUSQUEDA`
  palabras. Etapa 2: los `N_FINALISTAS` mejores de cada tarea **más la base**, reentrenados con todo train (500 mil);
  gana el de mejor F1 en val. La segunda etapa hace falta porque lo que gana con 100 mil palabras no siempre gana con
  500 mil (en a.ii, el mejor de `cap` en la etapa 1 quedaba por debajo de la base con todo train), y como la base
  siempre llega a la final, la búsqueda nunca puede terminar peor que la base.

Cada evaluación se agrega a `barrido.csv` apenas termina (columna `etapa`), y si el archivo ya existe se retoma
desde ahí (una corrida cortada no pierde lo hecho).

`python scripts/barrido_rf.py` corre las pruebas.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler

import metricas

SEED = 2026
N_CANDIDATOS = 20          # sorteados, además de la base
N_BUSQUEDA = 100_000       # palabras de train para entrenar cada candidato
N_ARBOLES = 100
N_FINALISTAS = 3        # por tarea, además de la base, que pasan a la etapa 2

# La configuración sin barrer de a.i y a.ii (nivel 1 de max_features = "sqrt", el default de sklearn).
BASE = {"max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 1, "nivel_max_features": 1,
        "class_weight": None}

ESPACIO = {
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2],
    "min_samples_leaf": [1, 2, 5, 10, 20],
    "nivel_max_features": [0, 1, 2],
    "class_weight": [None, "balanced"],
}

# nivel de max_features → valor de sklearn, según la cantidad de columnas del modelo
MAX_FEATURES_EMB = ["log2", "sqrt", 0.1]       # 768 columnas: 9, 27, 76 por corte
MAX_FEATURES_ATRIB = [1, "sqrt", 0.8]          # 11 columnas: 1, 3, 8 por corte (10 columnas: 1, 3, 8)


def candidatos():
    """Los 21 candidatos (la base primero), como dicts con `nivel_max_features` sin traducir."""
    sorteados = list(ParameterSampler(ESPACIO, n_iter=N_CANDIDATOS, random_state=SEED))
    sorteados = [c for c in sorteados if c != BASE]
    return [dict(BASE)] + sorteados[:N_CANDIDATOS]


def parametros_sklearn(candidato, niveles_max_features):
    """Traduce un candidato a los argumentos de `RandomForestClassifier`."""
    p = {k: v for k, v in candidato.items() if k != "nivel_max_features"}
    p["max_features"] = niveles_max_features[candidato["nivel_max_features"]]
    return {**p, "n_estimators": N_ARBOLES, "random_state": SEED, "n_jobs": -1}


def _clave(candidato):
    return json.dumps(candidato, sort_keys=True)


def _leer(archivo):
    if archivo and Path(archivo).exists():
        t = pd.read_csv(archivo)
        if "etapa" not in t:
            t["etapa"] = 1
        return t
    return pd.DataFrame()


def _evaluar(etapa, i, cand, k, X, y, X_val, y_val, niveles, filas, archivo, log):
    """Entrena un candidato para la tarea k, lo evalúa en val y agrega la fila. Devuelve el modelo."""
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


def barrer(X_train, y_train, X_val, y_val, niveles_max_features, archivo=None, log=print):
    """Las dos etapas. Devuelve (tabla con todas las evaluaciones, {tarea: candidato ganador},
    modelos ganadores entrenados con todo train, predicciones (N, 3) de los ganadores en val).

    `X_*` pueden ser arrays o DataFrames; `y_*` son (N, 3). Si `archivo` existe, retoma lo que ya está ahí.
    """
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
        if modelos[tarea] is None:   # el ganador estaba evaluado de una corrida anterior: se reentrena
            modelos[tarea] = RandomForestClassifier(**parametros_sklearn(lista[mejor], niveles_max_features))
            modelos[tarea].fit(X_train, y_train[:, k])
        pred[:, k] = modelos[tarea].predict(X_val)
        log(f"  {tarea}: gana el candidato {mejor} (F1 {mejor_f1:.4f} con todo train)")
    return pd.DataFrame(filas), ganadores, modelos, pred


def finalistas(tabla, tarea):
    """Los N_FINALISTAS mejores de la etapa 1 para la tarea, más la base (candidato 0). Empate → menor índice."""
    t = tabla[(tabla["etapa"] == 1) & (tabla["tarea"] == tarea)].sort_values(["f1", "candidato"],
                                                                             ascending=[False, True])
    elegidos = list(t["candidato"].iloc[:N_FINALISTAS])
    return sorted(set(elegidos) | {0})


def resumen(tabla):
    """Tabla ancha para mostrar: una fila por candidato, los hiperparámetros y el F1 de cada tarea en cada etapa."""
    params = tabla.drop_duplicates("candidato").set_index("candidato")[
        ["max_depth", "min_samples_leaf", "max_features", "class_weight"]]
    for etapa, sufijo in ((1, ""), (2, " (2)")):
        t = tabla[tabla["etapa"] == etapa]
        if len(t):
            ancha = t.pivot(index="candidato", columns="tarea", values="f1")
            params = params.join(ancha[[c for c in metricas.TAREAS if c in ancha]].add_suffix(sufijo))
    return params.sort_index()


def descripcion(niveles_max_features):
    """Lo que va en config.json de la corrida, para que quede escrito cómo se eligió."""
    return {"metodo": "candidatos sorteados (ParameterSampler) + base, en dos etapas, elegidos por F1 macro en val",
            "n_candidatos": len(candidatos()), "palabras_etapa_1": N_BUSQUEDA, "finalistas_por_tarea": N_FINALISTAS,
            "n_estimators": N_ARBOLES,
            "espacio": ESPACIO, "niveles_max_features": niveles_max_features, "semilla": SEED,
            "codigo": "scripts/barrido_rf.py"}


def _pruebas():
    c = candidatos()
    assert len(c) == N_CANDIDATOS + 1 and c[0] == BASE
    assert len({_clave(x) for x in c}) == len(c), "candidatos repetidos"
    assert c == candidatos(), "el sorteo tiene que ser determinista"
    p = parametros_sklearn(BASE, MAX_FEATURES_EMB)
    assert p["max_features"] == "sqrt" and p["max_depth"] == 20 and p["min_samples_split"] == 5
    assert parametros_sklearn(BASE, MAX_FEATURES_ATRIB)["max_features"] == "sqrt"
    # barrido de juguete: retoma desde el archivo sin reentrenar lo hecho
    import tempfile
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = np.stack([rng.integers(0, 2, 300), rng.integers(0, 4, 300), rng.integers(0, 4, 300)], axis=1)
    with tempfile.TemporaryDirectory() as d:
        arch = Path(d) / "barrido.csv"
        t1, g1, m1, p1 = barrer(X, y, X, y, MAX_FEATURES_ATRIB, archivo=arch, log=lambda *_: None)
        n2 = sum(len(finalistas(t1, t)) for t in metricas.TAREAS)
        assert len(t1) == 3 * len(c) + n2 and (t1["etapa"] == 2).sum() == n2
        assert all(0 in finalistas(t1, t) for t in metricas.TAREAS), "la base siempre llega a la final"
        t2, g2, m2, p2 = barrer(X, y, X, y, MAX_FEATURES_ATRIB, archivo=arch, log=lambda *_: None)
        assert len(t2) == len(t1), "al retomar no tiene que reevaluar nada"
        assert g1 == g2 and (p1 == p2).all(), "al retomar tiene que elegir lo mismo y predecir igual"
        for tarea in metricas.TAREAS:   # el ganador es el mejor de la etapa 2
            e2 = t1[(t1.etapa == 2) & (t1.tarea == tarea)]
            assert c.index(g1[tarea]) == e2.sort_values(["f1", "candidato"], ascending=[False, True]).candidato.iloc[0]
        assert resumen(t2).shape == (len(c), 4 + 6)
    print("ok")


if __name__ == "__main__":
    _pruebas()
