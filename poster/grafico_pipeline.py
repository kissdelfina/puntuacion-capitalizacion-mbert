"""Pipeline de datos horizontal para el póster.
Uso: uv run --with matplotlib python poster/grafico_pipeline.py  →  poster/pipeline.{png,svg}"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

AQUI = Path(__file__).parent
OSCURO, CLARO, TINTA, GRIS = "#028195", "#aadadb", "#1F2333", "#3D4352"

pasos = [  # (título, detalle)
    ("Limpieza", "filtros y sin\nduplicados"),
    ("División", "70/15/15 por\ndocumento"),
    ("Ventanas", "de 20 a 60\npalabras"),
    ("Tokens mBERT", "y etiquetas\npor token"),
]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"]})
ANCHO, ALTO = 15.4, 3.3
fig = plt.figure(figsize=(ANCHO, ALTO))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, ANCHO)
ax.set_ylim(0, ALTO)
ax.axis("off")

bw, bh, gap = 3.2, 2.5, 0.7
x0 = (ANCHO - (4 * bw + 3 * gap)) / 2
y0 = (ALTO - bh) / 2 - 0.1
for i, (titulo, detalle) in enumerate(pasos):
    x = x0 + i * (bw + gap)
    ax.add_patch(FancyBboxPatch((x, y0), bw, bh, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=CLARO, edgecolor="none"))
    ax.add_patch(Circle((x + bw / 2, y0 + bh), 0.32, facecolor=OSCURO, edgecolor="white", linewidth=3, zorder=3))
    ax.text(x + bw / 2, y0 + bh, str(i + 1), ha="center", va="center", fontsize=22, fontweight="bold",
            color="white", zorder=4)
    ax.text(x + bw / 2, y0 + bh - 0.85, titulo, ha="center", va="center", fontsize=26, fontweight="bold", color=TINTA)
    ax.text(x + bw / 2, y0 + 0.8, detalle, ha="center", va="center", fontsize=22, color=GRIS, linespacing=1.15)
    if i < 3:
        ax.add_patch(FancyArrowPatch((x + bw + 0.08, y0 + bh / 2), (x + bw + gap - 0.08, y0 + bh / 2),
                                     arrowstyle="-|>,head_length=0.5,head_width=0.32", mutation_scale=34,
                                     color=OSCURO, linewidth=5))

for ext in ("png", "svg"):
    fig.savefig(AQUI / f"pipeline.{ext}", dpi=300, transparent=True)
print("listo:", AQUI / "pipeline.png")
