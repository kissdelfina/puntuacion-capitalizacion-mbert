"""Métricas del TP: única fuente para evaluar todos los modelos (RF, RNN, BiRNN).

Convenciones (las mismas para todos los notebooks):

- **Nivel palabra.** Todo se evalúa por palabra, como la consigna. Un modelo que predice por token (RNN) pasa a
  palabras con `palabras_desde_tokens`: `ini` y `cap` del **primer** token de la palabra, `fin` del **último** (que
  es donde están las etiquetas en los datos y en el CSV de la cátedra). Las **predicciones** de la RNN no usan esa
  regla para `cap`: salen del último token (unidireccional) o del promedio de todos (bidireccional); ver
  `rnn.regla_cap`.
- **F1 macro por tarea con las clases fijas**: `ini` sobre 2 clases, `fin` sobre 4, `cap` sobre 4. Si una clase no
  aparece ni en la verdad ni en la predicción (pasa en subconjuntos chicos, p. ej. un corpus sin `¿`), queda afuera
  del promedio en vez de contar como F1 = 0 (`zero_division=nan`). Sobre val o test completos da lo mismo que
  `f1_score(..., average="macro")`.
- **Promedio**: la media simple de los tres F1. Sirve para ordenar modelos; en el póster se reportan los tres.
- **Predicción = argmax de las probabilidades del modelo, sin corregir priors** (la corrección empeora el F1 macro;
  ver `notebooks/rf_hiperparametros.ipynb`). Si se usan umbrales por clase, se eligen sobre una parte de val y se
  reporta en la otra.
- **Conjunto de evaluación común**: las palabras de `data/processed/rf/val_palabras.parquet` (1 de cada 50 de val, al
  azar, ~203 mil). El RF se evalúa ahí directamente; la RNN predice las ventanas completas y se queda con esas
  palabras con `en_muestra_rf`. Así los números de todos los modelos son comparables. Test no se mira hasta el final.
- **Registro**: `registrar` agrega una fila por modelo a `resultados/modelos.csv` (la tabla del póster).

    python scripts/metricas.py    # pruebas
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

RAIZ = Path(__file__).resolve().parents[1]
RF_DIR = RAIZ / "data" / "processed" / "rf"
REGISTRO = RAIZ / "resultados" / "modelos.csv"

TAREAS = ["ini", "fin", "cap"]
CLASES = {"ini": ["nada", "¿"], "fin": ["nada", ",", ".", "?"], "cap": ["0", "1", "2", "3"]}
NOMBRE_TAREA = {"ini": "Puntuación inicial", "fin": "Puntuación final", "cap": "Capitalización"}


def _columnas(y):
    """Acepta una matriz (N, 3) en el orden ini, fin, cap, o un dict/DataFrame con esas claves."""
    if isinstance(y, (dict, pd.DataFrame)):
        return {t: np.asarray(y[t]) for t in TAREAS}
    y = np.asarray(y)
    assert y.ndim == 2 and y.shape[1] == 3, f"se espera (N, 3) en orden {TAREAS}, vino {y.shape}"
    return {t: y[:, k] for k, t in enumerate(TAREAS)}


def f1_tarea(verdad, pred, tarea):
    return float(f1_score(verdad, pred, labels=range(len(CLASES[tarea])), average="macro", zero_division=np.nan))


def f1_tareas(verdad, pred):
    """F1 macro de cada tarea y el promedio de las tres. `verdad` y `pred`: (N, 3) o dict/DataFrame."""
    v, p = _columnas(verdad), _columnas(pred)
    f1 = {t: f1_tarea(v[t], p[t], t) for t in TAREAS}
    f1["promedio"] = float(np.mean([f1[t] for t in TAREAS]))
    return f1


def f1_por_clase(verdad, pred):
    """F1 de cada clase (una fila por tarea y clase) y su porcentaje en la verdad."""
    v, p = _columnas(verdad), _columnas(pred)
    filas = []
    for t in TAREAS:
        f1 = f1_score(v[t], p[t], labels=range(len(CLASES[t])), average=None, zero_division=np.nan)
        for i, c in enumerate(CLASES[t]):
            filas.append({"tarea": t, "clase": c, "f1": float(f1[i]), "% en la verdad": 100 * float((v[t] == i).mean())})
    return pd.DataFrame(filas).set_index(["tarea", "clase"])


def reporte(verdad, pred):
    """`classification_report` de las tres tareas con las clases fijas (precisión, recall y F1 por clase)."""
    v, p = _columnas(verdad), _columnas(pred)
    return "\n".join(f"== {NOMBRE_TAREA[t]} · F1 macro {f1_tarea(v[t], p[t], t):.4f}\n" +
                     classification_report(v[t], p[t], labels=range(len(CLASES[t])), target_names=CLASES[t],
                                           digits=4, zero_division=0)
                     for t in TAREAS)


def matrices_confusion(verdad, pred, normalizar="true"):
    """Una matriz por tarea (filas = verdad), normalizada por fila salvo `normalizar=None`."""
    v, p = _columnas(verdad), _columnas(pred)
    return {t: confusion_matrix(v[t], p[t], labels=range(len(CLASES[t])), normalize=normalizar) for t in TAREAS}


def por_grupo(verdad, pred, grupos):
    """F1 de cada tarea por grupo (p. ej. `meta["corpus"]`), con la cantidad de palabras."""
    v, p = _columnas(verdad), _columnas(pred)
    grupos = np.asarray(grupos)
    filas = {}
    for g in pd.unique(grupos):
        m = grupos == g
        filas[g] = {**f1_tareas({t: v[t][m] for t in TAREAS}, {t: p[t][m] for t in TAREAS}), "palabras": int(m.sum())}
    return pd.DataFrame(filas).T.sort_values("promedio", ascending=False)


def palabras_desde_tokens(palabra_idx, ini, fin, cap):
    """Pasa predicciones (o etiquetas) por token de UNA ventana a una por palabra.

    `palabra_idx`: índice de palabra de cada token (columna de tokens/{split}.parquet). Devuelve (n_palabras, 3):
    `ini` y `cap` del primer token de cada palabra, `fin` del último.
    """
    palabra_idx = np.asarray(palabra_idx)
    primero = np.r_[True, palabra_idx[1:] != palabra_idx[:-1]]
    ultimo = np.r_[primero[1:], True]
    return np.stack([np.asarray(ini)[primero], np.asarray(fin)[ultimo], np.asarray(cap)[primero]], axis=1)


def en_muestra_rf(pred_por_ventana, split="val"):
    """Elige, de las predicciones por palabra de todas las ventanas, las palabras de la muestra del RF.

    `pred_por_ventana`: dict {id de ventana: arreglo (n_palabras, 3)} (p. ej. con `palabras_desde_tokens`). Devuelve
    (pred (N, 3), verdad (N, 3), meta) en el mismo orden que `data/processed/rf/{split}_palabras.parquet`.
    """
    meta = pd.read_parquet(RF_DIR / f"{split}_palabras.parquet")
    pred = np.stack([pred_por_ventana[i][j] for i, j in zip(meta["id"], meta["palabra_idx"])])
    return pred, meta[TAREAS].to_numpy(), meta


def registrar(modelo, f1, split="val", palabras_train=None, notebook="", notas=""):
    """Agrega (o reemplaza, si ya está el mismo modelo y split) una fila en `resultados/modelos.csv`."""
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


def _pruebas():
    v = np.array([[0, 0, 0], [0, 1, 1], [1, 2, 0], [0, 3, 3], [0, 0, 1]])
    p = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 3], [1, 1, 1]])
    f1 = f1_tareas(v, p)
    # sin clases ausentes en ambos lados, coincide con el macro de sklearn por defecto
    for k, t in enumerate(TAREAS):
        assert np.isclose(f1[t], f1_score(v[:, k], p[:, k], average="macro")), t
    # cap 2 no está ni en la verdad ni en la predicción: no cuenta (no baja el promedio a la fuerza)
    assert np.isclose(f1["cap"], np.mean([f1_score(v[:, 2] == c, p[:, 2] == c) for c in (0, 1, 3)]))
    assert np.isclose(f1["promedio"], np.mean([f1[t] for t in TAREAS]))
    # una clase que se predice y no existe cuenta como F1 = 0
    assert np.isclose(f1_tarea(np.array([0, 0]), np.array([0, 1]), "ini"), (2 / 3 + 0) / 2)
    # tokens -> palabras: "¿cómo estás?" con "est ##ás" -> fin del último token, cap del primero
    w = palabras_desde_tokens([0, 1, 1], ini=[1, 0, 0], fin=[0, 0, 3], cap=[1, 0, 0])
    assert w.tolist() == [[1, 0, 1], [0, 3, 0]]
    assert f1_por_clase(v, p).shape == (10, 2)
    print("ok")


def _verificar_con_datos(split="val", n=3000):
    """Con los datos: reducir las etiquetas por token de cada ventana tiene que dar las etiquetas del RF."""
    if not (RF_DIR / f"{split}_palabras.parquet").exists():
        return
    meta = pd.read_parquet(RF_DIR / f"{split}_palabras.parquet").iloc[:n]
    t = pd.read_parquet(RAIZ / "data" / "processed" / "tokens" / f"{split}.parquet",
                        filters=[("id", "in", list(set(meta["id"])))])
    por_ventana = {r.id: palabras_desde_tokens(r.palabra_idx, r.ini, r.fin, r.cap) for r in t.itertuples()}
    pred = np.stack([por_ventana[i][j] for i, j in zip(meta["id"], meta["palabra_idx"])])
    assert (pred == meta[TAREAS].to_numpy()).all()
    assert f1_tareas(meta[TAREAS], pred)["promedio"] == 1.0
    print(f"ok con datos ({n} palabras de {split})")


if __name__ == "__main__":
    _pruebas()
    _verificar_con_datos()
