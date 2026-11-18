# Guarda los RF ganadores de una corrida con --barrido en data/modelos/rf_{ai,aii}_<nombre>/.
# rf.py no los guarda porque pesan cientos de MB: acá se reentrenan con los hiperparámetros de su config.json
# (random_state es fijo, así que salen iguales) y se chequea que den el mismo F1 en val.
#   uv run python scripts/guardar_rf.py --modelo a.ii --nombre A2hp_forma_tokens
import argparse
import json
import sys
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from tp2 import metricas as M
from tp2 import rf

DESTINO = rf.RAIZ / "data" / "modelos"


def main():
    ap = argparse.ArgumentParser()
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
        modelo.set_params(n_jobs=1)  # para predecir de a una frase sin abrir procesos
        joblib.dump(modelo, d / f"{tarea}.joblib", compress=3)
        mb = (d / f"{tarea}.joblib").stat().st_size / 1e6
        rf.log(f"{tarea}: F1 {f1[tarea]:.4f} (igual al de la búsqueda), {time.time() - t0:.0f} s, {mb:.0f} MB")

    info = {
        "modelo": a.modelo, "corrida": a.nombre,
        "entrada": config["entrada"],
        "como_armar_la_entrada": ("promedio de las filas de mbert_word_embeddings.npy (tabla de embeddings de entrada "
                                  "de bert-base-multilingual-cased) de los subtokens de cada palabra, float32 (N, 768)"
                                  if a.modelo == "a.i" else "src/tp2/atributos.py: atributos(palabras, n_tokens)"),
        "clases": dict(M.CLASES),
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
