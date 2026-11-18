"""Mejor época (por F1 promedio en todo val) de cada corrida de RNN.

    uv run python experimentos/resumen.py corrida                      # una línea, para el aviso
    uv run python experimentos/resumen.py --csv tanda corrida1 ...     # tabla en resultados/rnn/tanda.csv
"""
import argparse
import json

import pandas as pd
from tp2.rnn import RAIZ

RNN = RAIZ / "resultados" / "rnn"
CLASES = [("ini", "¿", "f1_abre"), ("fin", ",", "f1_coma"), ("fin", ".", "f1_punto"), ("fin", "?", "f1_cierra")]


def parametros(cf):
    # LSTM (PyTorch usa dos vectores de sesgo) + cabezas lineales (2 + 4 + 4 clases)
    h, dirs = cf["h"], 2 if cf.get("bidireccional") else 1
    lstm = sum(dirs * 4 * (h * ((768 if c == 0 else dirs * h) + h) + 2 * h) for c in range(cf["capas"]))
    return lstm + (dirs * h + 1) * 10


def fila(n):
    h = pd.read_csv(RNN / n / "historial.csv")
    # las corridas anteriores al 14/11 no siempre tienen todo val; ahí se usa el conjunto común
    col = "valcompleto_f1_promedio" if "valcompleto_f1_promedio" in h else "val_f1_promedio"
    m = h.loc[h[col].idxmax()]
    cf = json.loads((RNN / n / "config.json").read_text())
    f = {"corrida": n, "capas": cf["capas"], "h": cf["h"], "dropout": cf["dropout"], "lr": cf["lr"],
         "lr_emb": cf.get("lr_emb", 0), "parametros": parametros(cf), "mejor_epoca": int(m["epoca"]), "epocas": len(h)}
    for t in ["ini", "fin", "cap", "promedio"]:
        if f"valcompleto_f1_{t}" in m:
            f[f"completo_{t}"] = round(m[f"valcompleto_f1_{t}"], 4)
    for t in ["ini", "fin", "cap", "promedio"]:
        f[f"comun_{t}"] = round(m[f"val_f1_{t}"], 4)
    pc = RNN / n / "f1_por_clase_completo.csv"
    if pc.exists():
        c = pd.read_csv(pc)
        for tarea, clase, nombre in CLASES:
            f[nombre] = round(c.loc[(c["tarea"] == tarea) & (c["clase"] == clase), "f1"].iloc[0], 4)
    f["min_por_epoca"] = round(h["segundos"].mean() / 60, 1)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corridas", nargs="+")
    ap.add_argument("--csv", help="nombre del csv en resultados/rnn/ (sin .csv)")
    a = ap.parse_args()

    filas = [fila(n) for n in a.corridas if (RNN / n / "historial.csv").exists()]
    if not a.csv:
        for f in filas:
            print(f"época {f['mejor_epoca']}/{f['epocas']}, F1 todo val {f.get('completo_promedio', '-')} "
                  f"(común {f['comun_promedio']})")
        return
    t = pd.DataFrame(filas)
    t.to_csv(RNN / f"{a.csv}.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
