"""Vuelve a elegir la mejor época de corridas ya terminadas de rnn.py con el F1 en **todo val** en vez del conjunto
común (el criterio que usa rnn.py desde el 14/11).

    uv run python scripts/reelegir_epoca.py                       # todas las corridas que tienen epoca_NN.pt
    uv run python scripts/reelegir_epoca.py birnn_3capas rnn_3capas
    uv run python scripts/reelegir_epoca.py --solo-ver            # solo la tabla, sin GPU ni cambios

Para cada corrida toma del historial.csv la época con mayor `valcompleto_f1_promedio` (o de la tarea sola, si se
entrenó una sola). Si es otra que la de mejor.pt: carga data/modelos/{nombre}/epoca_NN.pt, la evalúa en val (y
chequea que dé lo mismo que el historial), regenera los reportes y las dos filas de resultados/modelos.csv
(`rnn.reportar`), guarda el mejor.pt anterior como mejor_comun.pt y escribe el nuevo mejor.pt. También rehace la
columna `mejor` del historial. Las corridas sin `valcompleto_*` en el historial o sin los epoca_NN.pt se saltean.

Resumen en resultados/rnn/reelegir_epoca.csv. Necesita la GPU (evalúa todo val): correrlo en la 3090.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import metricas as M  # noqa: E402
import rnn as R  # noqa: E402

RESUMEN = R.RESULTADOS / "reelegir_epoca.csv"


def criterio(config):
    lam = dict(zip(R.TAREAS, config.get("lambdas", [1, 1, 1])))
    unica = [t for t in R.TAREAS if lam[t] > 0]
    return unica[0] if len(unica) == 1 else "promedio"


def candidatas(nombres, revisar_pesos=True):
    """(nombre, historial, config, época por común, época por todo val) de cada corrida que se puede reelegir."""
    if not nombres:
        nombres = sorted(p.parent.name for p in R.RESULTADOS.glob("*/historial.csv"))
    for n in nombres:
        h = pd.read_csv(R.RESULTADOS / n / "historial.csv")
        config = json.loads((R.RESULTADOS / n / "config.json").read_text())
        c = criterio(config)
        if f"valcompleto_f1_{c}" not in h:
            print(f"[{n}] sin F1 de todo val por época: se saltea")
            continue
        ep_comun = int(h.loc[h[f"val_f1_{c}"].idxmax(), "epoca"])
        ep_todo = int(h.loc[h[f"valcompleto_f1_{c}"].idxmax(), "epoca"])
        if revisar_pesos and not (R.MODELOS / n / f"epoca_{ep_todo:02d}.pt").exists():
            print(f"[{n}] falta data/modelos/{n}/epoca_{ep_todo:02d}.pt: se saltea")
            continue
        yield n, h, config, c, ep_comun, ep_todo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nombres", nargs="*", help="corridas (por defecto, todas las de resultados/rnn)")
    ap.add_argument("--solo-ver", action="store_true", help="muestra qué cambiaría, sin evaluar ni escribir nada")
    ap.add_argument("--forzar", action="store_true", help="regenera los reportes aunque la época no cambie")
    a = ap.parse_args()

    corridas = list(candidatas(a.nombres, not a.solo_ver))
    filas = []
    for n, h, config, c, ep_comun, ep_todo in corridas:
        fila_c = h.loc[h["epoca"] == ep_comun].iloc[0]
        fila_t = h.loc[h["epoca"] == ep_todo].iloc[0]
        filas.append({"corrida": n, "criterio": c, "epoca_comun": ep_comun, "epoca_todo_val": ep_todo,
                      "epocas": len(h),
                      "todo_val_antes": round(fila_c[f"valcompleto_f1_{c}"], 4),
                      "todo_val_ahora": round(fila_t[f"valcompleto_f1_{c}"], 4),
                      "comun_antes": round(fila_c[f"val_f1_{c}"], 4),
                      "comun_ahora": round(fila_t[f"val_f1_{c}"], 4)})
    tabla = pd.DataFrame(filas)
    if tabla.empty:
        sys.exit("no hay corridas para reelegir")
    tabla["cambia"] = tabla["epoca_comun"] != tabla["epoca_todo_val"]
    print(tabla.to_string(index=False))
    if a.solo_ver:
        return

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = R.Split("val", disp)
    pos_rf, meta_rf = R.indices_muestra_rf(val)
    corpus_val = np.repeat(val.corpus, np.diff(val.off_palabras))
    tabla_emb = np.load(R.EMB)
    registro = pd.read_csv(M.REGISTRO)

    for (n, h, config, c, ep_comun, ep_todo), fila in zip(corridas, filas):
        dir_mod, dir_res = R.MODELOS / n, R.RESULTADOS / n
        actual = torch.load(dir_mod / "mejor.pt", map_location="cpu").get("epoca") if (dir_mod / "mejor.pt").exists() else None
        if actual == ep_todo and not a.forzar:
            print(f"[{n}] mejor.pt ya es la época {ep_todo}: no cambia nada")
            continue
        ck = torch.load(dir_mod / f"epoca_{ep_todo:02d}.pt", map_location=disp)
        cf = ck["config"]
        modelo = R.RNNMultitarea(tabla_emb, cf["h"], cf["capas"], cf["dropout"], cf.get("celda", "lstm"),
                                 cf.get("bidireccional", False), cf.get("proyeccion", 0),
                                 cf.get("cabezas", "lineal")).to(disp)
        faltan = modelo.load_state_dict(ck["modelo"], strict=False).missing_keys
        assert faltan in ([], ["emb.weight"]), faltan
        _, p, v, _ = R.evaluar(modelo, val, cf.get("k", 0))
        f1_todo = M.f1_tareas(v, p)[c]
        esperado = h.loc[h["epoca"] == ep_todo, f"valcompleto_f1_{c}"].iloc[0]
        print(f"[{n}] época {ep_todo} (antes {actual}): F1 {c} en todo val {f1_todo:.4f} (historial {esperado:.4f})")
        if abs(f1_todo - esperado) > 5e-4:
            print(f"[{n}] ¡no coincide con el historial! no se cambia nada")
            fila["error"] = f"evaluado {f1_todo:.4f} vs historial {esperado:.4f}"
            continue

        previa = registro[(registro["modelo"] == f"RNN {n}")]
        palabras_train = previa["palabras_train"].iloc[0] if len(previa) else None
        R.reportar(dir_res, n, p.astype(np.int8), v.astype(np.int8), pos_rf, meta_rf, corpus_val, palabras_train,
                   cf.get("notas", ""))
        if (dir_mod / "mejor.pt").exists() and not (dir_mod / "mejor_comun.pt").exists():
            shutil.move(dir_mod / "mejor.pt", dir_mod / "mejor_comun.pt")
        torch.save({**ck, "criterio": "todo val"}, dir_mod / "mejor.pt")
        serie = h[f"valcompleto_f1_{c}"]
        h["mejor"] = (serie > serie.cummax().shift(fill_value=-1.0)).astype(int)
        h.to_csv(dir_res / "historial.csv", index=False, float_format="%.5f")
        del modelo
        if disp.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(filas).to_csv(RESUMEN, index=False)
    print(f"resumen en {RESUMEN.relative_to(R.RAIZ)}")


if __name__ == "__main__":
    main()
