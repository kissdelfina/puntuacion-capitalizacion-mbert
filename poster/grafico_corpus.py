"""Gráfico de la mezcla de train por corpus para el póster.
Uso: uv run --with matplotlib python poster/grafico_corpus.py  →  poster/corpus_train.{png,svg}"""
from pathlib import Path

import matplotlib.pyplot as plt

AQUI = Path(__file__).parent
BETO, LN = "#028195", "#aadadb"
TINTA, GRIS = "#1F2333", "#5A6070"

corpus = [  # (nombre, % de train, ¿es de BETO?)
    ("OpenSubtitles", 38.3, True),
    ("La Nación", 15.0, False),
    ("Wikipedia", 15.0, True),
    ("Europarl", 10.0, True),
    ("GlobalVoices", 10.0, True),
    ("TED", 6.7, True),
    ("NewsCommentary", 5.0, True),
]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"]})
fig, ax = plt.subplots(figsize=(10, 6.5))
nombres = [c[0] for c in corpus]
valores = [c[1] for c in corpus]
colores = [BETO if c[2] else LN for c in corpus]
y = range(len(corpus))[::-1]

ax.barh(list(y), valores, color=colores, height=0.68, edgecolor="none")
for yi, v in zip(y, valores):
    etiqueta = f"{v:.1f}".replace(".", ",").replace(",0", "") + " %"
    ax.text(v + 0.8, yi, etiqueta, va="center", ha="left", fontsize=24, color=TINTA)

ax.set_yticks(list(y), nombres, fontsize=24, color=TINTA)
ax.tick_params(axis="y", length=0, pad=10)
ax.set_xticks([])
ax.set_xlim(0, 46)
for lado in ("top", "right", "bottom", "left"):
    ax.spines[lado].set_visible(False)

ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BETO), plt.Rectangle((0, 0), 1, 1, color=LN)],
          labels=["Corpus de BETO (85 %)", "La Nación (15 %)"], loc="lower right",
          frameon=False, fontsize=22, labelcolor=TINTA, handlelength=1.2, handleheight=1.2)
ax.set_title("Train: 25 M de palabras", loc="left", fontsize=28, fontweight="bold", color=TINTA, pad=16)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(AQUI / f"corpus_train.{ext}", dpi=300, transparent=True)
print("listo:", AQUI / "corpus_train.png")
