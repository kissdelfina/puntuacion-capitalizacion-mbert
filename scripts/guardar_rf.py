"""Guarda los Random Forest ganadores de una corrida con búsqueda de hiperparámetros, para usarlos fuera del TP
(por ejemplo, en la página web de prueba).

    uv run python scripts/guardar_rf.py                         # a.i embeddings_hp (el modelo del póster)
    uv run python scripts/guardar_rf.py --modelo a.ii --nombre A2hp_forma_tokens

rf.py no guarda los bosques (pesan cientos de MB). Este script los reentrena con los hiperparámetros ganadores de
resultados/{rf_ai,rf_aii}/{nombre}/config.json y las mismas 500 mil palabras de train. Con random_state fijo salen
idénticos a los de la búsqueda: se verifica que el F1 en val coincida con el del config antes de guardar.

Salida en data/modelos/rf_{ai,aii}_{nombre}/:
    {ini,fin,cap}.joblib   un RandomForestClassifier por tarea (cargar con joblib.load; misma versión de sklearn)
    info.json              entrada, clases de cada tarea, hiperparámetros, F1 en val y versiones
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).parent))
import metricas as M  # noqa: E402
import rf  # noqa: E402

DESTINO = rf.RAIZ / "data" / "modelos"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="a.i", choices=["a.i", "a.ii"])
    ap.add_argument("--nombre", default="embeddings_hp")
    a = ap.parse_args()

    config = json.loads((rf.RESULTADOS[a.modelo] / a.nombre / "config.json").read_text(encoding="utf-8"))
    params = config["parametros_por_tarea"]
    columnas = "completo" if a.modelo == "a.i" or "n_tokens" in config["entrada"] else "forma"
    (Xtr, ytr, _), (Xva, yva, _) = (v for v in rf.cargar(a.modelo, columnas).values())

    d = DESTINO / f"rf_{a.modelo.replace('.', '')}_{a.nombre}"
    d.mkdir(parents=True, exist_ok=True)
    f1 = {}
    for k, tarea in enumerate(M.TAREAS):
        t0 = time.time()
        modelo = RandomForestClassifier(**params[tarea], n_jobs=-1).fit(Xtr, ytr[:, k])
        f1[tarea] = M.f1_tarea(yva[:, k], modelo.predict(Xva), tarea)
        esperado = config["f1"][tarea]
        if not np.isclose(f1[tarea], esperado, atol=1e-9):
            raise SystemExit(f"{tarea}: F1 {f1[tarea]:.6f} distinto del de la búsqueda ({esperado:.6f}); no se guarda")
        modelo.set_params(n_jobs=1)          # para servir de a una frase, sin abrir procesos
        joblib.dump(modelo, d / f"{tarea}.joblib", compress=3)
        mb = (d / f"{tarea}.joblib").stat().st_size / 1e6
        rf.log(f"{tarea}: F1 {f1[tarea]:.4f} (igual al de la búsqueda) · {time.time() - t0:.0f} s · {mb:.0f} MB")

    info = {
        "modelo": a.modelo, "corrida": a.nombre,
        "entrada": config["entrada"],
        "como_armar_la_entrada": ("promedio de las filas de mbert_word_embeddings.npy (tabla de embeddings de entrada "
                                  "de bert-base-multilingual-cased) de los subtokens de cada palabra, float32 (N, 768)"
                                  if a.modelo == "a.i" else "scripts/atributos.py: atributos(palabras, n_tokens)"),
        "clases": {t: c for t, c in M.CLASES.items()},
        "salida": "predict() da el índice de la clase; ini y cap del primer token, fin del último",
        "parametros_por_tarea": params,
        "f1_val": {**f1, "promedio": float(np.mean(list(f1.values())))},
        "versiones": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                      "joblib": joblib.__version__, "numpy": np.__version__},
    }
    (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    rf.log(f"listo → {d.relative_to(rf.RAIZ)}/")


if __name__ == "__main__":
    main()
