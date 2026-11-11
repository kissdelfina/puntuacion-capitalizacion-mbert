"""Gráficos de las corridas de la RNN a partir de resultados/rnn/{corrida}/historial.csv.

    uv run python scripts/graficar_rnn.py c0 c0_lr3e-4 c0_lr1e-3 c0_lr3e-3 --etiquetas "lr 3e-4" "lr 1e-3" "lr 3e-3"

Genera en docs/figuras/:
    {prefijo}_f1.png       F1 en val por época (una columna por tarea y el promedio), una línea por corrida
    {prefijo}_perdida.png  pérdida de la muestra de train y de val por época, un panel por corrida
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "docs" / "figuras"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # orden categorial fijo
TINTA, TINTA2, GRILLA = "#1a1a19", "#5f5e58", "#e4e3de"
TITULOS = {"ini": "Puntuación inicial", "fin": "Puntuación final", "cap": "Capitalización", "promedio": "Promedio"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRILLA,
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
                     "axes.titlecolor": TINTA, "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def ejes_epoca(ax, h):
    ax.set_xticks(h["epoca"][::2] if len(h) > 10 else h["epoca"])
    ax.set_xlabel("época")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefijo")
    ap.add_argument("corridas", nargs="+")
    ap.add_argument("--etiquetas", nargs="+")
    a = ap.parse_args()
    etiquetas = a.etiquetas or a.corridas
    hs = [pd.read_csv(RAIZ / "resultados" / "rnn" / c / "historial.csv") for c in a.corridas]
    SALIDA.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), constrained_layout=True)
    for ax, t in zip(axes, TITULOS):
        for h, e, color in zip(hs, etiquetas, SERIES):
            ax.plot(h["epoca"], h[f"val_f1_{t}"], color=color, lw=2, marker="o", ms=5, label=e)
        ax.set_title(TITULOS[t], loc="left", fontsize=11)
        ejes_epoca(ax, max(hs, key=len))   # la corrida más larga define el eje
    axes[0].set_ylabel("F1 macro (val)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
    fig.savefig(SALIDA / f"{a.prefijo}_f1.png", dpi=150)

    fig, axes = plt.subplots(1, len(hs), figsize=(4.2 * len(hs), 3.2), sharey=True, constrained_layout=True)
    for ax, h, e in zip(axes if len(hs) > 1 else [axes], hs, etiquetas):
        ax.plot(h["epoca"], h["trainm_perdida"], color=SERIES[0], lw=2, marker="o", ms=5, label="train (muestra)")
        ax.plot(h["epoca"], h["val_perdida"], color=SERIES[1], lw=2, marker="o", ms=5, label="val")
        ax.set_title(e, loc="left", fontsize=11)
        ejes_epoca(ax, h)
    (axes[0] if len(hs) > 1 else axes).set_ylabel("pérdida (CE ini + fin + cap)")
    (axes[-1] if len(hs) > 1 else axes).legend(loc="upper right")
    fig.savefig(SALIDA / f"{a.prefijo}_perdida.png", dpi=150)
    print(f"{SALIDA}/{a.prefijo}_{{f1,perdida}}.png")


if __name__ == "__main__":
    main()
