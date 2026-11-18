"""Figuras del póster con la paleta del grupo (#028195, #aadadb).
Uso: uv run --with matplotlib python poster/graficos_poster.py  →  poster/contexto.png, poster/f1_por_clase.png y poster/arquitectura.png
Los números son F1 en el conjunto común de val (resultados/*/f1_por_clase.csv): RF ajustados, c4b_shift3_h512
(uni k = 3), c1_base (uni sin shift) y birnn_3capas_coma1.5_preg1.5_h512_drop04 (BiRNN)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

AQUI = Path(__file__).parent
OSCURO, CLARO, TINTA, GRIS, BORDE = "#028195", "#aadadb", "#1F2333", "#5A6070", "#C9CED6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})


def contexto():
    """Qué tokens ve cada modelo para etiquetar el token del medio, y su F1 promedio."""
    filas = [  # (modelo, detalle, tokens que ve, F1 promedio)
        ("RF (a.i y a.ii)", "solo la palabra", range(5, 6), "0,45 · 0,54"),
        ("RNN sin shift", "solo el pasado", range(0, 6), "0,62"),
        ("RNN, shift k = 3", "pasado + 3 tokens", range(0, 9), "0,78"),
        ("BiRNN", "toda la ventana", range(0, 11), "0,82"),
    ]
    W, H = 15.4, 4.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x_tok, lado, paso = 4.6, 0.62, 0.72
    ax.text(x_tok + 5 * paso + lado / 2, H - 0.3, "token a etiquetar", ha="center", va="center", fontsize=20, color=TINTA)
    ax.annotate("", xy=(x_tok + 5 * paso + lado / 2, H - 0.62), xytext=(x_tok + 5 * paso + lado / 2, H - 0.45),
                arrowprops=dict(arrowstyle="-|>", color=TINTA, lw=2))
    ax.text(W - 0.15, H - 0.3, "F1 prom.", ha="right", va="center", fontsize=20, color=GRIS)
    for r, (nombre, detalle, ve, f1) in enumerate(filas):
        y = H - 1.45 - r * 0.84
        ax.text(0.1, y + 0.42, nombre, ha="left", va="center", fontsize=24, fontweight="bold", color=TINTA)
        ax.text(0.1, y + 0.05, detalle, ha="left", va="center", fontsize=20, color=GRIS)
        for i in range(11):
            objetivo, visto = i == 5, i in ve
            ax.add_patch(FancyBboxPatch((x_tok + i * paso, y), lado, lado, boxstyle="round,pad=0,rounding_size=0.08",
                                        facecolor=TINTA if objetivo else OSCURO if visto else "white",
                                        edgecolor=TINTA if objetivo else OSCURO if visto else BORDE, linewidth=2))
        ax.text(W - 0.15, y + lado / 2, f1, ha="right", va="center", fontsize=28, fontweight="bold", color=OSCURO)
    fig.savefig(AQUI / "contexto.png", dpi=300, transparent=True)


def f1_por_clase():
    """Barras agrupadas de F1 por clase; con número, la clase más difícil de cada modelo."""
    clases = ["¿", ",", ".", "?", "cap 1", "cap 2", "cap 3"]
    modelos = {
        "a.ii RF atributos": ([0.277, 0.151, 0.137, 0.066, 0.289, 0.225, 0.377], "#C5CBD3"),
        "a.i RF embeddings": ([0.300, 0.218, 0.236, 0.114, 0.458, 0.618, 0.602], "#7D8794"),
        "b) RNN": ([0.648, 0.550, 0.751, 0.598, 0.838, 0.592, 0.841], CLARO),
        "c) BiRNN": ([0.703, 0.637, 0.793, 0.646, 0.866, 0.651, 0.868], OSCURO),
    }
    fig, ax = plt.subplots(figsize=(15.4, 6.1))
    x = np.arange(len(clases))
    ancho = 0.2
    for j, (nombre, (vals, color)) in enumerate(modelos.items()):
        pos = x + (j - 1.5) * ancho
        ax.bar(pos, vals, ancho * 0.92, color=color, label=nombre, edgecolor="none")
        k = int(np.argmin(vals))
        dx, ha = (0.06, "right") if j % 2 == 0 else (-0.06, "left")  # pares vecinos: se separan
        ax.text(pos[k] + dx, vals[k] + 0.02, f"{vals[k]:.2f}".replace(".", ","), ha=ha, va="bottom",
                fontsize=22, fontweight="bold", color=TINTA)
    ax.set_xticks(x, clases, fontsize=30, fontweight="bold", color=TINTA)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,50", "0,75", "1"], fontsize=22, color=GRIS)
    ax.set_ylabel("F1", fontsize=22, color=GRIS)
    ax.grid(axis="y", color="#E3E6EA", linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(BORDE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4, frameon=False, fontsize=24,
              labelcolor=TINTA, handlelength=1.2, handleheight=1.0)
    fig.tight_layout()
    fig.savefig(AQUI / "f1_por_clase.png", dpi=300, transparent=True)


def arquitectura():
    """La RNN multitarea sobre el ejemplo de la consigna, con las máscaras de la pérdida."""
    tokens = ["dó", "##nde", "están", "ahora"]
    salida = {  # por fila: valor por token; None = fuera de la pérdida (máscara)
        "Inicial": ["¿", None, "", ""],
        "Final": [None, "", "", "?"],
        "Mayús.": ["1", "1", "0", "0"],
    }
    W, H = 15.0, 6.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    cx = [5.0, 7.45, 9.9, 12.35]
    cw = 1.9

    def caja(x, y, w, h, fc, ec, lw=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=fc, edgecolor=ec, linewidth=lw))

    def etiqueta(y, titulo, detalle):
        ax.text(0.1, y + 0.17, titulo, ha="left", va="center", fontsize=22, fontweight="bold", color=TINTA)
        ax.text(0.1, y - 0.2, detalle, ha="left", va="center", fontsize=18, color=GRIS)

    def flecha(x, y0, y1):
        ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.8))

    # entrada
    y_in = 0.35
    etiqueta(y_in + 0.3, "Entrada", "tokens en minúscula")
    for x, t in zip(cx, tokens):
        caja(x - 0.8, y_in, 1.6, 0.6, "white", BORDE)
        ax.text(x, y_in + 0.3, t, ha="center", va="center", fontsize=24, family="monospace", color=TINTA)
        flecha(x, y_in + 0.62, 1.3)
    # embedding
    y_emb = 1.35
    etiqueta(y_emb + 0.18, "Embedding mBERT", "768 dim., congelado")
    tonos = ["#D5DAE0", "#B8BFC9", "#E6E9ED", "#C9CED6", "#A9B1BC", "#DDE1E6", "#BFC5CE", "#CFD4DB"]
    for x in cx:
        for i, c in enumerate(tonos):
            ax.add_patch(plt.Rectangle((x - 0.8 + i * 0.2, y_emb), 0.18, 0.36, color=c))
        flecha(x, y_emb + 0.4, 2.05)
    # BiLSTM
    y_rnn = 2.1
    etiqueta(y_rnn + 0.35, "BiLSTM 3 × 512", "lee en los dos sentidos")
    for i, x in enumerate(cx):
        caja(x - 0.65, y_rnn, 1.3, 0.7, CLARO, OSCURO)
        flecha(x, y_rnn + 0.72, 3.25)
        if i < 3:
            ax.annotate("", xy=(cx[i + 1] - 0.7, y_rnn + 0.48), xytext=(x + 0.7, y_rnn + 0.48),
                        arrowprops=dict(arrowstyle="-|>", color=OSCURO, lw=2.5))
            ax.annotate("", xy=(x + 0.7, y_rnn + 0.22), xytext=(cx[i + 1] - 0.7, y_rnn + 0.22),
                        arrowprops=dict(arrowstyle="-|>", color="#7D8794", lw=2.5))
    # tres cabezas: salida con máscaras
    y_tab, fh = 3.3, 0.62
    etiqueta(y_tab + 3 * fh - 0.05, "3 cabezas lineales", "una por tarea")
    for r, (fila, vals) in enumerate(salida.items()):
        y = y_tab + (2 - r) * fh
        ax.text(3.85, y + fh / 2, fila, ha="right", va="center", fontsize=21, color=TINTA)
        for x, v in zip(cx, vals):
            if v is None:
                ax.add_patch(plt.Rectangle((x - cw / 2, y), cw, fh, facecolor="#F1F3F5", edgecolor="white",
                                           hatch="///", linewidth=0))
                ax.add_patch(plt.Rectangle((x - cw / 2, y), cw, fh, fill=False, edgecolor=BORDE, linewidth=1.2))
            else:
                marcado = v not in ("", "0")
                ax.add_patch(plt.Rectangle((x - cw / 2, y), cw, fh, facecolor=CLARO if marcado else "white",
                                           edgecolor=BORDE, linewidth=1.2))
                ax.text(x, y + fh / 2, v, ha="center", va="center", fontsize=24,
                        fontweight="bold" if marcado else "normal", color=TINTA)
    # salida reconstruida
    y_out = y_tab + 3 * fh + 0.75
    ax.annotate("", xy=((cx[0] + cx[-1]) / 2, y_out - 0.05), xytext=((cx[0] + cx[-1]) / 2, y_tab + 3 * fh + 0.05),
                arrowprops=dict(arrowstyle="-|>", color=GRIS, lw=1.8))
    ax.text(0.1, y_out + 0.32, "Salida", ha="left", va="center", fontsize=22, fontweight="bold", color=TINTA)
    ax.text((cx[0] + cx[-1]) / 2, y_out + 0.32, "¿Dónde están ahora?", ha="center", va="center", fontsize=30,
            fontweight="bold", color=OSCURO)
    # leyenda de la máscara, a la derecha de la tabla
    lx = cx[-1] + cw / 2 + 0.25
    ax.add_patch(plt.Rectangle((lx, y_tab + 2 * fh + 0.1), 0.42, 0.42, facecolor="#F1F3F5", edgecolor=BORDE,
                               hatch="///", linewidth=1.2))
    ax.text(lx, y_tab + 2 * fh - 0.1, "fuera de\nla pérdida", ha="left", va="top", fontsize=17, color=GRIS,
            linespacing=1.1)
    fig.savefig(AQUI / "arquitectura.png", dpi=300, transparent=True)


if __name__ == "__main__":
    contexto()
    f1_por_clase()
    arquitectura()
    print("listo")
