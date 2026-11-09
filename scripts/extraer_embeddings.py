"""Tabla de embeddings estáticos de mBERT -> data/processed/mbert_word_embeddings.npy (119.547 x 768, float32).

    python scripts/extraer_embeddings.py

Es exactamente la tabla que pide la consigna (`model.embeddings.word_embeddings.weight`; fila = token_id), pero se lee
solo ese tensor del archivo de pesos (`model.safetensors`, ~700 MB, queda en el caché de HuggingFace), sin cargar
BertModel ni instalar torch. Tarda ~20 s después de la descarga.
"""
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

MODELO = "bert-base-multilingual-cased"
SALIDA = Path(__file__).resolve().parents[1] / "data" / "processed" / "mbert_word_embeddings.npy"

if __name__ == "__main__":
    with safe_open(hf_hub_download(MODELO, "model.safetensors"), "np") as f:
        E = f.get_tensor("bert.embeddings.word_embeddings.weight")
    assert E.shape == (119547, 768), E.shape
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    np.save(SALIDA, E)
    print(f"{SALIDA}: {E.shape}, {E.dtype}, {E.nbytes / 1e6:.0f} MB")
