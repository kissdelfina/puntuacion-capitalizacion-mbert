"""Demo pública (Hugging Face Spaces): escribís una frase en minúsculas y sin signos, y cada RNN la devuelve con
mayúsculas y puntuación. La predicción es la de scripts/predecir.py (copiado en codigo/ por space/preparar.py)."""
import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import BertTokenizerFast

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "codigo"))
import predecir as P  # noqa: E402

# Tabla de embeddings estáticos de mBERT: se lee del archivo de pesos oficial (igual que scripts/extraer_embeddings.py)
with safe_open(hf_hub_download(P.MODELO_BERT, "model.safetensors"), "np") as f:
    TABLA = f.get_tensor("bert.embeddings.word_embeddings.weight")
TOK = BertTokenizerFast.from_pretrained(P.MODELO_BERT)
MODELOS = []   # (etiqueta, modelo, k)
for m in json.loads((AQUI / "modelos" / "modelos.json").read_text()):
    modelo, k, _ = P.cargar_modelo(AQUI / "modelos" / m["archivo"], TABLA)
    MODELOS.append((m["etiqueta"], modelo, k))

COLUMNAS = ["palabra", "tokens", "¿", "p(¿)", "final", "p(final)", "mayúsculas", "p(may.)"]
CAP = {0: "minúscula", 1: "Inicial", 2: "mIxTa", 3: "TODO"}
EJEMPLOS = [
    "hola como estas yo bien y vos",
    "donde queda la facultad de ciencias exactas",
    "el presidente de la nasa viajo a buenos aires el martes",
    "no se si voy a poder ir pero te aviso mañana",
    "que hora es",
]


def responder(texto):
    salidas, tablas = [], []
    for _, modelo, k in MODELOS:
        salida, filas = P.predecir(modelo, k, TOK, texto or "")
        salidas.append(salida)
        tablas.append([[r["palabra"], " ".join(r["tokens"]), "" if r["ini"] == "vacío" else "¿",
                        round(float(r["p_ini"]), 2), "" if r["fin"] == "vacío" else r["fin"],
                        round(float(r["p_fin"]), 2), CAP[r["cap"]], round(float(r["p_cap"]), 2)] for r in filas])
    return salidas + tablas


with gr.Blocks(title="Puntuación y mayúsculas") as demo:
    gr.Markdown("# Puntuación y mayúsculas con RNN\n"
                "Escribí una frase en español **en minúsculas y sin signos**. Cada modelo agrega `¿`, `,` `.` `?` y "
                "las mayúsculas. Usan solo los embeddings estáticos de mBERT y una LSTM (unidireccional o "
                "bidireccional).\n\n*Trabajo Práctico II · Aprendizaje Automático II*")
    entrada = gr.Textbox(label="Frase", placeholder="hola como estas", lines=2)
    boton = gr.Button("Predecir", variant="primary")
    salidas = [gr.Textbox(label=etiqueta, interactive=False) for etiqueta, _, _ in MODELOS]
    with gr.Accordion("Detalle por palabra (clase elegida y su probabilidad)", open=False):
        tablas = []
        for etiqueta, _, _ in MODELOS:
            gr.Markdown(f"**{etiqueta}**")
            tablas.append(gr.Dataframe(headers=COLUMNAS, interactive=False, wrap=True))
    gr.Examples(EJEMPLOS, inputs=entrada)
    boton.click(responder, entrada, salidas + tablas)
    entrada.submit(responder, entrada, salidas + tablas)

if __name__ == "__main__":
    demo.launch()
