"""Diagramas de arquitectura para el póster.

1. rnn_multitarea:  una RNN compartida con tres capas de salida por token.
2. rnn_separadas:   tres RNN independientes, una por tarea.
3. rnn_cascada:     tres RNN en cadena; cada una recibe, además del embedding, lo que predijo la anterior.

Genera .svg, .pdf y .png en esta misma carpeta:
    python diagramas_rnn.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

AQUI = Path(__file__).parent

# Ejemplo: "Hola, ¿qué tal?" -> entrada "hola qué tal"
TOKENS = ["hol", "##a", "qué", "tal"]
TAREAS = {
    "ini": dict(nombre="Puntuación inicial", corto="inicial", clases=2, color="#2a78d6",
                pred=["", "", "¿", ""]),
    "fin": dict(nombre="Puntuación final", corto="final", clases=4, color="#eb6834",
                pred=["", ",", "", "?"]),
    "cap": dict(nombre="Capitalización", corto="capital.", clases=4, color="#1baf7a",
                pred=["1", "1", "0", "0"]),
}

TINTA, TINTA2, GRIS, LINEA = "#0b0b0b", "#52514c", "#898781", "#c3c2bb"
FONDO_EMB, RNN_COMP = "#f0efec", "#6250d6"

DX = 1.75                                    # separación entre pasos de tiempo
Y_TOK, Y_EMB, Y_RNN, Y_HEAD, Y_PRED = 0.0, 1.25, 2.75, 4.35, 5.25

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})


def claro(hex_color, a=0.14):
    """Mezcla el color con blanco (relleno suave)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#" + "".join(f"{round(255 - (255 - c) * a):02x}" for c in (r, g, b))


def caja(ax, x, y, w, h, texto="", fc="white", ec=TINTA2, lw=1.2, **kw):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    if texto:
        ax.text(x, y, texto, ha="center", va="center", zorder=4, **kw)


def flecha(ax, x0, y0, x1, y1, color=GRIS, lw=1.2):
    ax.annotate("", (x1, y1), (x0, y0), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11,
                                shrinkA=0, shrinkB=0))


def vector(ax, x, y, n=6, s=0.17, color=GRIS, extra=None):
    """Embedding dibujado como un vector de celdas. `extra` = (color, signo): celda concatenada al final
    con la predicción de la red anterior."""
    se = 0.34 if extra else 0
    x0 = x - (n * s + se) / 2
    for k in range(n):
        ax.add_patch(Rectangle((x0 + k * s, y - s / 2), s, s, fc=claro(color, 0.25 + 0.5 * ((k * 3) % n) / n),
                               ec="white", lw=0.8, zorder=3))
    if extra:
        col, signo = extra
        xe = x0 + n * s
        ax.add_patch(Rectangle((xe, y - se / 2), se, se, fc=col if signo else claro(col, 0.25), ec="white",
                               lw=0.8, zorder=3))
        ax.text(xe + se / 2, y, signo or "∅", ha="center", va="center", fontsize=10 if signo else 8,
                weight="bold", color="white" if signo else col, zorder=4)
    return x0


def panel(ax, x_ini, tareas, color_rnn, titulo=None, previa=None):
    xs = [x_ini + i * DX for i in range(len(TOKENS))]
    # entrada + embedding
    for x, t in zip(xs, TOKENS):
        caja(ax, x, Y_TOK, 1.15, 0.5, t, fc="white", ec=LINEA, fontsize=12, family="DejaVu Sans Mono",
             color=TINTA)
        flecha(ax, x, Y_TOK + 0.25, x, Y_EMB - 0.2)
        extra = (TAREAS[previa]["color"], TAREAS[previa]["pred"][xs.index(x)]) if previa else None
        vector(ax, x, Y_EMB, extra=extra)
        flecha(ax, x, Y_EMB + 0.12, x, Y_RNN - 0.33)
    # celdas recurrentes
    flecha(ax, xs[0] - DX * 0.62, Y_RNN, xs[0] - 0.55, Y_RNN, color=color_rnn, lw=1.6)
    ax.text(xs[0] - DX * 0.47, Y_RNN + 0.1, "h₀", ha="center", va="bottom", fontsize=10, color=TINTA2)
    for i, x in enumerate(xs):
        caja(ax, x, Y_RNN, 1.1, 0.66, fc=claro(color_rnn), ec=color_rnn, lw=1.6)
        if i < len(xs) - 1:
            ax.text(x + DX / 2, Y_RNN + 0.1, f"h{'₁₂₃₄₅₆'[i]}", ha="center", va="bottom", fontsize=10,
                    color=TINTA2)
            flecha(ax, x + 0.55, Y_RNN, xs[i + 1] - 0.55, Y_RNN, color=color_rnn, lw=1.6)
    # capas de salida
    n = len(tareas)
    ancho = 0.52 if n > 1 else 1.15
    sep = 0.58
    for x in xs:
        for j, k in enumerate(tareas):
            tarea = TAREAS[k]
            xh = x + (j - (n - 1) / 2) * sep
            flecha(ax, x, Y_RNN + 0.33, xh, Y_HEAD - 0.24, color=tarea["color"], lw=1.1)
            caja(ax, xh, Y_HEAD, ancho, 0.46, "softmax" if n == 1 else "", fc=tarea["color"],
                 ec=tarea["color"], fontsize=8.5, color="white", weight="bold")
    for i, x in enumerate(xs):
        for j, k in enumerate(tareas):
            tarea = TAREAS[k]
            xh = x + (j - (n - 1) / 2) * sep
            p = tarea["pred"][i]
            ax.text(xh, Y_PRED, p if p else "∅", ha="center", va="center",
                    fontsize=15 if p else 11, weight="bold", color=tarea["color"] if p else LINEA)
    if titulo:
        ax.text(xs[0] - 0.6, Y_PRED + 0.75, titulo, ha="left", va="center", fontsize=13, weight="bold",
                color=color_rnn)
    return xs


def etiquetas_filas(ax, x, etiquetas):
    for y, (t, sub) in zip((Y_TOK, Y_EMB, Y_RNN, Y_HEAD, Y_PRED), etiquetas):
        ax.text(x, y + (0.13 if sub else 0), t, ha="right", va="center", fontsize=10.5, color=TINTA,
                weight="bold")
        if sub:
            ax.text(x, y - 0.17, sub, ha="right", va="center", fontsize=8.5, color=TINTA2)


def leyenda_tareas(ax, x, y):
    for k, tarea in TAREAS.items():
        ax.add_patch(Rectangle((x, y - 0.13), 0.26, 0.26, fc=tarea["color"], ec="none"))
        ax.text(x + 0.38, y, f"{tarea['nombre']} ({tarea['clases']} clases)", va="center", fontsize=10,
                color=TINTA)
        x += 0.38 + 0.125 * len(tarea["nombre"]) + 1.7


def guardar(fig, nombre):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(AQUI / f"{nombre}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15,
                    facecolor="white")
    plt.close(fig)


FILAS = [("Entrada", "tokens en minúscula"), ("Embedding mBERT", "768 dim., congelado"),
         ("RNN", "paso a paso"), ("Capas de salida", "lineal + softmax"), ("Predicción", "")]


def diagrama_multitarea():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    xs = panel(ax, 0, ["ini", "fin", "cap"], RNN_COMP)
    etiquetas_filas(ax, -1.45, FILAS)
    leyenda_tareas(ax, -3.4, Y_PRED + 1.0)
    ax.text(-3.4, Y_TOK - 0.85, 'Texto original: "Hola, ¿qué tal?"   ·   ∅ = sin signo', fontsize=9.5,
            color=TINTA2, va="center")
    ax.set_xlim(-3.6, xs[-1] + 0.9)
    ax.set_ylim(Y_TOK - 1.1, Y_PRED + 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    guardar(fig, "rnn_multitarea")


def diagrama_separadas():
    fig, ax = plt.subplots(figsize=(19, 5.6))
    ancho_panel = DX * len(TOKENS) + 1.1
    x0 = 0
    for k in TAREAS:
        tarea = TAREAS[k]
        panel(ax, x0, [k], tarea["color"],
              titulo=f"{tarea['nombre']} ({tarea['clases']} clases)")
        x0 += ancho_panel
    etiquetas_filas(ax, -1.45, FILAS)
    ax.text(-3.4, Y_TOK - 0.85, 'Texto original: "Hola, ¿qué tal?"   ·   ∅ = sin signo   ·   '
            'las tres RNN reciben la misma entrada y se entrenan por separado', fontsize=9.5,
            color=TINTA2, va="center")
    ax.set_xlim(-3.6, x0 - 1.1 + 0.2)
    ax.set_ylim(Y_TOK - 1.1, Y_PRED + 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    guardar(fig, "rnn_separadas")


# Cascada con inserción: la grilla de "slots" es el texto ya puntuado; cada red ve solo los slots que ya existen.
SLOTS = [("hol", None), ("##a", None), (",", "fin"), ("¿", "ini"), ("qué", None), ("tal", None), ("?", "fin")]
ORIGINALES = [i for i, (_, k) in enumerate(SLOTS) if k is None]          # slots de los tokens de entrada
# (tarea, slot del token que predice el signo, slot donde se inserta)
INSERCIONES = [("ini", 4, 3), ("fin", 1, 2), ("fin", 5, 6)]
DY_PANEL = Y_PRED + 2.0


def panel_cascada(ax, y0, tarea_k, presentes):
    tarea = TAREAS[tarea_k]
    col = tarea["color"]
    xs = {s: s * DX for s in presentes}
    for s in presentes:
        x, (texto, origen) = xs[s], SLOTS[s]
        if origen:   # signo insertado: viene de una red anterior
            c = TAREAS[origen]["color"]
            caja(ax, x, y0 + Y_TOK, 0.7, 0.5, texto, fc=claro(c, 0.18), ec=c, lw=1.4, fontsize=14,
                 weight="bold", color=c)
        else:
            caja(ax, x, y0 + Y_TOK, 1.15, 0.5, texto, fc="white", ec=LINEA, fontsize=12,
                 family="DejaVu Sans Mono", color=TINTA)
        flecha(ax, x, y0 + Y_TOK + 0.25, x, y0 + Y_EMB - 0.2)
        vector(ax, x, y0 + Y_EMB)
        flecha(ax, x, y0 + Y_EMB + 0.12, x, y0 + Y_RNN - 0.33)
    # cadena recurrente
    orden = sorted(presentes)
    x_prim = xs[orden[0]]
    flecha(ax, x_prim - DX * 0.62, y0 + Y_RNN, x_prim - 0.55, y0 + Y_RNN, color=col, lw=1.6)
    ax.text(x_prim - DX * 0.47, y0 + Y_RNN + 0.1, "h₀", ha="center", va="bottom", fontsize=10, color=TINTA2)
    for n, s in enumerate(orden):
        x = xs[s]
        caja(ax, x, y0 + Y_RNN, 1.1, 0.66, fc=claro(col), ec=col, lw=1.6)
        if n < len(orden) - 1:
            x2 = xs[orden[n + 1]]
            ax.text((x + x2) / 2, y0 + Y_RNN + 0.1, f"h{'₁₂₃₄₅₆₇'[n]}", ha="center", va="bottom",
                    fontsize=10, color=TINTA2)
            flecha(ax, x + 0.55, y0 + Y_RNN, x2 - 0.55, y0 + Y_RNN, color=col, lw=1.6)
    # salidas solo en los tokens originales (los signos insertados se enmascaran)
    for i, s in enumerate(ORIGINALES):
        x = xs[s]
        flecha(ax, x, y0 + Y_RNN + 0.33, x, y0 + Y_HEAD - 0.24, color=col, lw=1.1)
        caja(ax, x, y0 + Y_HEAD, 1.15, 0.46, "softmax", fc=col, ec=col, fontsize=8.5, color="white",
             weight="bold")
        p = tarea["pred"][i]
        ax.text(x, y0 + Y_PRED, p or "∅", ha="center", va="center", fontsize=15 if p else 11,
                weight="bold", color=col if p else LINEA)
    for s in presentes:
        if SLOTS[s][1]:
            ax.text(xs[s], y0 + Y_HEAD, "sin salida", ha="center", va="center", fontsize=8, color=GRIS,
                    style="italic")
    # título a la izquierda
    nombre = f"{list(TAREAS).index(tarea_k) + 1}. {tarea['nombre']}"
    ax.text(-1.3, y0 + Y_RNN + 0.45, nombre, ha="right", va="center", fontsize=13, weight="bold", color=col)
    ax.text(-1.3, y0 + Y_RNN - 0.05, f"{tarea['clases']} clases", ha="right", va="center", fontsize=10,
            color=TINTA2)
    return xs


def diagrama_cascada():
    fig, ax = plt.subplots(figsize=(13, 17))
    etapas = [("ini", ORIGINALES), ("fin", sorted(ORIGINALES + [3])), ("cap", list(range(len(SLOTS))))]
    entradas = ["entrada: tokens", "entrada: tokens + ¿ predichos", "entrada: tokens + ¿ , . ? predichos"]
    for n, ((k, presentes), ent) in enumerate(zip(etapas, entradas)):
        y0 = n * DY_PANEL
        panel_cascada(ax, y0, k, presentes)
        ax.text(-1.3, y0 + Y_RNN - 0.45, ent, ha="right", va="center", fontsize=9.5, color=TINTA2)
    # conectores: predicción de la red k -> signo insertado en la entrada de las redes siguientes
    for k, s_pred, s_ins in INSERCIONES:
        col = TAREAS[k]["color"]
        n_origen = list(TAREAS).index(k)
        y_ini = n_origen * DY_PANEL + Y_PRED + 0.3
        x_pred, x_ins = s_pred * DX, s_ins * DX
        for n_dest in range(n_origen + 1, len(TAREAS)):
            y_dest = n_dest * DY_PANEL + Y_TOK - 0.27
            if n_dest == n_origen + 1:
                ax.plot([x_pred, x_ins], [y_ini, y_dest - 0.25], color=col, lw=1.5, ls=(0, (4, 3)), zorder=2)
                flecha(ax, x_ins, y_dest - 0.25, x_ins, y_dest, color=col, lw=1.5)
            else:   # sigue de largo por el carril libre (entre slots) hasta la red 3
                x_carril = x_ins - DX / 2
                y_med = (n_origen + 1) * DY_PANEL + Y_TOK - 0.6
                ax.plot([x_ins, x_carril, x_carril, x_ins], [y_med, y_med, y_dest - 0.35, y_dest - 0.35],
                        color=col, lw=1.5, ls=(0, (4, 3)), zorder=2)
                flecha(ax, x_ins, y_dest - 0.36, x_ins, y_dest, color=col, lw=1.5)
    # nombres de filas (a la derecha del panel de abajo)
    x_der = (len(SLOTS) - 1) * DX + 0.95
    for y, (t, sub) in zip((Y_TOK, Y_EMB, Y_RNN, Y_HEAD, Y_PRED), FILAS):
        ax.text(x_der, y + (0.13 if sub else 0), t, ha="left", va="center", fontsize=10.5, color=TINTA,
                weight="bold")
        if sub:
            ax.text(x_der, y - 0.17, sub, ha="left", va="center", fontsize=8.5, color=TINTA2)
    ax.text(-5.6, Y_TOK - 0.95, 'Texto original: "Hola, ¿qué tal?"   ·   ∅ = sin signo   ·   los signos insertados '
            'usan su embedding de mBERT y no tienen salida', fontsize=9.5, color=TINTA2, va="center")
    ax.text(-5.6, Y_TOK - 1.45, "Entrenamiento: se insertan los signos reales, mezclados con una fracción de los "
            "predichos por la red anterior.  Inferencia: solo los predichos.", fontsize=9.5, color=TINTA2,
            va="center")
    ax.set_xlim(-5.8, x_der + 3.2)
    ax.set_ylim(Y_TOK - 1.8, 2 * DY_PANEL + Y_PRED + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    guardar(fig, "rnn_cascada")


if __name__ == "__main__":
    diagrama_multitarea()
    diagrama_separadas()
    diagrama_cascada()
    print("ok:", sorted(p.name for p in AQUI.glob("rnn_*")))
