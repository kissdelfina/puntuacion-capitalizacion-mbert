"""Prueba a mano: le pasás una frase y la devuelve con mayúsculas y puntuación según una RNN entrenada con
scripts/rnn.py.

    uv run python scripts/predecir.py --modelos rnn_basica "hola como estas yo bien y vos"
    uv run python scripts/predecir.py --modelos rnn_basica birnn_basica          # modo interactivo (una frase por línea)
    uv run python scripts/predecir.py --modelos birnn_basica --detalle "donde vive juan"   # + tabla por palabra

La frase puede venir escrita de cualquier forma: primero pasa por `etiquetas.etiquetar`, igual que el texto de
entrenamiento (minúsculas, sin signos), y después se tokeniza palabra por palabra con el tokenizador de mBERT.
`¿` y la capitalización salen del primer token de cada palabra y la puntuación final del último, como en la
evaluación. Usa data/modelos/{nombre}/mejor.pt (o ultimo.pt con --ultimo).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import etiquetas as E  # noqa: E402
import rnn as R  # noqa: E402

MODELO_BERT = "bert-base-multilingual-cased"
INI = ["vacío", "¿"]
FIN = ["vacío", ",", ".", "?"]


def cargar_modelo(ruta, E_tabla):
    """`ruta`: un checkpoint de rnn.py (data/modelos/{nombre}/mejor.pt) o uno reducido de space/preparar.py."""
    ck = torch.load(ruta, map_location="cpu")
    c = ck["config"]
    modelo = R.RNNMultitarea(E_tabla, c["h"], c["capas"], c["dropout"], c.get("celda", "lstm"),
                             c.get("bidireccional", False), c.get("proyeccion", 0), c.get("cabezas", "lineal"))
    faltan = modelo.load_state_dict(ck["modelo"], strict=False).missing_keys
    assert faltan in ([], ["emb.weight"]), faltan
    modelo.eval()
    return modelo, c.get("k", 0), ck.get("epoca")


@torch.no_grad()
def predecir(modelo, k, tok, texto):
    """Devuelve (texto reconstruido, filas por palabra con la predicción y su probabilidad)."""
    palabras = [p for p, *_ in E.etiquetar(texto)]
    if not palabras:
        return "", []
    enc = tok(palabras, is_split_into_words=True, add_special_tokens=False)
    ids, pal = enc["input_ids"], enc.word_ids()
    T = len(ids)
    x = torch.tensor([ids + [0] * k])
    z = R.recortar(modelo(x, torch.tensor([T + k])), k, T)
    prob = {t: torch.softmax(z[t][0], -1).numpy() for t in z}
    primero = [j for j in range(T) if j == 0 or pal[j - 1] != pal[j]]
    ultimo = [j for j in range(T) if j == T - 1 or pal[j + 1] != pal[j]]
    filas = []
    for w, (a, b) in enumerate(zip(primero, ultimo)):
        i, f, c = (int(np.argmax(prob["ini"][a])), int(np.argmax(prob["fin"][b])), int(np.argmax(prob["cap"][a])))
        filas.append({"palabra": palabras[w], "tokens": tok.convert_ids_to_tokens(ids[a:b + 1]),
                      "ini": INI[i], "p_ini": prob["ini"][a][i], "fin": FIN[f], "p_fin": prob["fin"][b][f],
                      "cap": c, "p_cap": prob["cap"][a][c]})
    salida = E.reconstruir([(r["palabra"], r["ini"], r["fin"], r["cap"]) for r in filas])
    return salida, filas


def mostrar_detalle(filas):
    print(f"    {'palabra':<16}{'tokens':<28}{'ini':>8}{'fin':>10}{'cap':>9}")
    for r in filas:
        toks = " ".join(r["tokens"])
        print(f"    {r['palabra']:<16}{toks[:27]:<28}{r['ini']:>5} {r['p_ini']:.2f}{r['fin']:>6} {r['p_fin']:.2f}"
              f"{r['cap']:>4} {r['p_cap']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frases", nargs="*", help="sin frases: modo interactivo")
    ap.add_argument("--modelos", nargs="+", required=True, help="nombres de corridas de rnn.py (data/modelos/{nombre})")
    ap.add_argument("--ultimo", action="store_true", help="usa ultimo.pt en vez de mejor.pt")
    ap.add_argument("--detalle", action="store_true", help="tabla por palabra con la clase y su probabilidad")
    a = ap.parse_args()

    from transformers import BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(MODELO_BERT)
    tabla = np.load(R.EMB)
    modelos = {}
    for n in a.modelos:
        modelos[n] = cargar_modelo(R.MODELOS / n / ("ultimo.pt" if a.ultimo else "mejor.pt"), tabla)
        print(f"[{n}] época {modelos[n][2]} · k = {modelos[n][1]}", file=sys.stderr)
    ancho = max(map(len, modelos))

    def responder(frase):
        for n, (modelo, k, _) in modelos.items():
            salida, filas = predecir(modelo, k, tok, frase)
            print(f"  {n:<{ancho}} → {salida}")
            if a.detalle:
                mostrar_detalle(filas)

    if a.frases:
        for f in a.frases:
            print(f"> {f}")
            responder(f)
        return
    print("Escribí una frase por línea (Ctrl-D para salir).", file=sys.stderr)
    while True:
        try:
            f = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if f.strip():
            responder(f)


if __name__ == "__main__":
    main()
