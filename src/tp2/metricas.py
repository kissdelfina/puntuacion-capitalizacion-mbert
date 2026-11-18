# Métricas de todos los modelos, por palabra: F1 macro de cada tarea y el promedio de las tres
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

RAIZ = Path(__file__).resolve().parents[2]
RF_DIR = RAIZ / "data" / "processed" / "rf"
REGISTRO = RAIZ / "resultados" / "modelos.csv"

TAREAS = ["ini", "fin", "cap"]
CLASES = {"ini": ["nada", "¿"], "fin": ["nada", ",", ".", "?"], "cap": ["0", "1", "2", "3"]}
NOMBRE_TAREA = {"ini": "Puntuación inicial", "fin": "Puntuación final", "cap": "Capitalización"}


# acepta una matriz (N, 3) con columnas ini, fin, cap, o un dict/DataFrame
def _columnas(y):
    if isinstance(y, (dict, pd.DataFrame)):
        return {t: np.asarray(y[t]) for t in TAREAS}
    y = np.asarray(y)
    return {t: y[:, k] for k, t in enumerate(TAREAS)}


# una clase que no aparece ni en la verdad ni en la predicción no entra en el promedio (zero_division=nan)
def f1_tarea(verdad, pred, tarea):
    return float(f1_score(verdad, pred, labels=range(len(CLASES[tarea])), average="macro", zero_division=np.nan))


def f1_tareas(verdad, pred):
    v, p = _columnas(verdad), _columnas(pred)
    f1 = {t: f1_tarea(v[t], p[t], t) for t in TAREAS}
    f1["promedio"] = float(np.mean([f1[t] for t in TAREAS]))
    return f1


def f1_por_clase(verdad, pred):
    v, p = _columnas(verdad), _columnas(pred)
    filas = []
    for t in TAREAS:
        f1 = f1_score(v[t], p[t], labels=range(len(CLASES[t])), average=None, zero_division=np.nan)
        for i, c in enumerate(CLASES[t]):
            filas.append({"tarea": t, "clase": c, "f1": float(f1[i]), "% en la verdad": 100 * float((v[t] == i).mean())})
    return pd.DataFrame(filas).set_index(["tarea", "clase"])


def reporte(verdad, pred):
    v, p = _columnas(verdad), _columnas(pred)
    return "\n".join(f"== {NOMBRE_TAREA[t]}, F1 macro {f1_tarea(v[t], p[t], t):.4f}\n" +
                     classification_report(v[t], p[t], labels=range(len(CLASES[t])), target_names=CLASES[t],
                                           digits=4, zero_division=0)
                     for t in TAREAS)


def matrices_confusion(verdad, pred, normalizar="true"):
    v, p = _columnas(verdad), _columnas(pred)
    return {t: confusion_matrix(v[t], p[t], labels=range(len(CLASES[t])), normalize=normalizar) for t in TAREAS}


# F1 por grupo, por ejemplo por corpus
def por_grupo(verdad, pred, grupos):
    v, p = _columnas(verdad), _columnas(pred)
    grupos = np.asarray(grupos)
    filas = {}
    for g in pd.unique(grupos):
        m = grupos == g
        filas[g] = {**f1_tareas({t: v[t][m] for t in TAREAS}, {t: p[t][m] for t in TAREAS}), "palabras": int(m.sum())}
    return pd.DataFrame(filas).T.sort_values("promedio", ascending=False)


# agrega (o reemplaza) la fila del modelo en resultados/modelos.csv
def registrar(modelo, f1, split="val", palabras_train=None, notebook="", notas=""):
    fila = {"modelo": modelo, "split": split, **{t: round(f1[t], 4) for t in TAREAS + ["promedio"]},
            "palabras_train": palabras_train, "notebook": notebook, "notas": notas,
            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M")}
    tabla = pd.read_csv(REGISTRO) if REGISTRO.exists() else pd.DataFrame(columns=list(fila))
    tabla = tabla[~((tabla["modelo"] == modelo) & (tabla["split"] == split))]
    tabla = pd.concat([tabla, pd.DataFrame([fila])], ignore_index=True).sort_values(["split", "promedio"],
                                                                                     ascending=[True, False])
    REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(REGISTRO, index=False)
    return tabla
