# RNN multitarea (modelos b y c): datos, modelo y evaluación. El entrenamiento está en scripts/rnn.py
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

from tp2 import metricas as M

RAIZ = Path(__file__).resolve().parents[2]
TOKENS = RAIZ / "data" / "processed" / "tokens"
EMB = RAIZ / "data" / "processed" / "mbert_word_embeddings.npy"
MODELOS = RAIZ / "data" / "modelos"

TAREAS = M.TAREAS
N_CLASES = {"ini": 2, "fin": 4, "cap": 4}


# un split entero en la GPU: los tokens de todas las ventanas en un solo arreglo, y dónde empieza cada ventana
class Split:
    def __init__(self, nombre, dispositivo, escala=1.0, semilla=0):
        t = pq.read_table(TOKENS / f"{nombre}.parquet")
        if escala < 1:
            rng = np.random.default_rng(semilla)
            t = t.take(np.sort(rng.choice(t.num_rows, int(t.num_rows * escala), replace=False)))
        self.ids_ventana = t.column("id").to_pylist()
        self.corpus = t.column("corpus").to_numpy(zero_copy_only=False)
        listas = {c: t.column(c).combine_chunks() for c in ["token_ids", "palabra_idx", "ini", "fin", "cap"]}
        offsets = listas["token_ids"].offsets.to_numpy().astype(np.int64)
        plano = {c: a.values.to_numpy() for c, a in listas.items()}
        pidx = plano["palabra_idx"]
        primero = np.ones(len(pidx), bool)
        primero[1:] = pidx[1:] != pidx[:-1]
        primero[offsets[:-1]] = True
        ultimo = np.ones(len(pidx), bool)
        ultimo[:-1] = primero[1:]
        n_pal = np.add.reduceat(primero, offsets[:-1])
        assert (n_pal == t.column("n_palabras").to_numpy()).all()

        self.n = t.num_rows
        self.n_tokens = len(pidx)
        self.n_palabras = int(n_pal.sum())
        self.largos_np = np.diff(offsets)
        self.off_palabras = np.r_[0, np.cumsum(n_pal)]
        d = dispositivo
        self.offsets = torch.from_numpy(offsets[:-1]).to(d)
        self.largos = torch.from_numpy(self.largos_np).to(d)
        self.ids = torch.from_numpy(plano["token_ids"].astype(np.int64)).to(d)
        self.y = {k: torch.from_numpy(plano[k].astype(np.int64)).to(d) for k in TAREAS}
        self.primero = torch.from_numpy(primero).to(d)
        self.ultimo = torch.from_numpy(ultimo).to(d)

    # padding a la derecha, más k [PAD] al final para el shift
    def batch(self, idx, k):
        idx = torch.as_tensor(idx, device=self.ids.device)
        largos = self.largos[idx]
        T = int(largos.max())
        pos = torch.arange(T, device=idx.device)
        valido = pos[None, :] < largos[:, None]
        g = torch.where(valido, self.offsets[idx][:, None] + pos[None, :], 0)
        x = torch.where(valido, self.ids[g], 0)
        if k:
            x = F.pad(x, (0, k))
        y = {t: self.y[t][g] for t in TAREAS}
        mascaras = {"ini": valido & self.primero[g], "fin": valido & self.ultimo[g], "cap": valido}
        return x, y, mascaras, g, valido

    # agrupa ventanas de largo parecido; para entrenar mezcla, ordena dentro de bloques y mezcla los batches
    def batches(self, tam, rng=None, por_bloque=50):
        if rng is None:
            orden = np.argsort(self.largos_np, kind="stable")
            return [orden[i:i + tam] for i in range(0, self.n, tam)]
        orden = rng.permutation(self.n)
        bloque = tam * por_bloque
        lotes = []
        for i in range(0, self.n, bloque):
            b = orden[i:i + bloque]
            b = b[np.argsort(self.largos_np[b], kind="stable")]
            lotes += [b[j:j + tam] for j in range(0, len(b), tam)]
        rng.shuffle(lotes)
        return lotes

    def submuestra(self, fraccion, semilla):
        rng = np.random.default_rng(semilla)
        return np.sort(rng.choice(self.n, max(1, int(self.n * fraccion)), replace=False))


class RNNMultitarea(nn.Module):
    def __init__(self, E, h=256, capas=1, dropout=0.2, bidireccional=False, proyeccion=0, cabezas="lineal"):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True, padding_idx=0)
        d_in = E.shape[1]
        self.proy = None
        if proyeccion:
            self.proy = nn.Sequential(nn.Linear(d_in, proyeccion), nn.LayerNorm(proyeccion))
            d_in = proyeccion
        self.bidireccional = bidireccional
        self.rnn = nn.LSTM(d_in, h, num_layers=capas, batch_first=True, bidirectional=bidireccional,
                       dropout=dropout if capas > 1 else 0)
        self.drop = nn.Dropout(dropout)
        d_out = 2 * h if bidireccional else h
        if cabezas == "mlp":
            self.cabezas = nn.ModuleDict({t: nn.Sequential(nn.Linear(d_out, h), nn.ReLU(), nn.Dropout(dropout),
                                                           nn.Linear(h, N_CLASES[t])) for t in TAREAS})
        else:
            self.cabezas = nn.ModuleDict({t: nn.Linear(d_out, N_CLASES[t]) for t in TAREAS})

    def forward(self, x, largos=None):
        e = self.emb(x)
        if self.proy is not None:
            e = self.proy(e)
        if self.bidireccional:  # para que la vuelta no empiece leyendo el padding
            empaquetado = nn.utils.rnn.pack_padded_sequence(e, largos.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.rnn(empaquetado)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        else:
            h, _ = self.rnn(e)
        h = self.drop(h)
        return {t: c(h) for t, c in self.cabezas.items()}


# con shift k, la salida del token t es la que sale después de leer el t+k
def recortar(logits, k, T):
    return {t: z[:, k:k + T] for t, z in logits.items()}


# capitalización de la palabra: del último token en la uni (el único que leyó la palabra entera), del promedio en la bi
def regla_cap(bidireccional):
    return "promedio" if bidireccional else "ultimo"


@torch.no_grad()
def evaluar(modelo, split, k, idx=None, tam=1024):
    # predicción por palabra: ini del primer token, fin del último y cap según regla_cap
    modelo.eval()
    disp = split.ids.device
    pred = {t: torch.zeros(split.n_tokens, dtype=torch.int64, device=disp) for t in TAREAS}
    prob_cap = torch.zeros(split.n_tokens, len(M.CLASES["cap"]), device=disp)
    usado = torch.zeros(split.n_tokens, dtype=torch.bool, device=disp)
    suma = {t: 0.0 for t in TAREAS}
    cuenta = {t: 0 for t in TAREAS}
    lotes = split.batches(tam) if idx is None else [idx[np.argsort(split.largos_np[idx])][i:i + tam]
                                                     for i in range(0, len(idx), tam)]
    for b in lotes:
        x, y, m, g, valido = split.batch(b, k)
        z = recortar(modelo(x, valido.sum(1) + k), k, y["ini"].shape[1])
        for t in TAREAS:
            suma[t] += F.cross_entropy(z[t][m[t]], y[t][m[t]], reduction="sum").item()
            cuenta[t] += int(m[t].sum())
            pred[t][g[valido]] = z[t].argmax(-1)[valido]
        prob_cap[g[valido]] = torch.softmax(z["cap"].float(), -1)[valido]
        usado[g[valido]] = True
    perdidas = {t: suma[t] / max(cuenta[t], 1) for t in TAREAS}
    perdidas["total"] = sum(perdidas[t] for t in TAREAS)
    primeros, ultimos = split.primero & usado, split.ultimo & usado
    if regla_cap(modelo.bidireccional) == "ultimo":
        cap = pred["cap"][ultimos]
    else:  # el argmax de la suma es el mismo que el del promedio
        palabra = torch.cumsum(split.primero.long(), 0) - 1
        suma_cap = torch.zeros(int(palabra[-1]) + 1, prob_cap.shape[1], device=disp).index_add_(0, palabra, prob_cap)
        cap = suma_cap[palabra[primeros]].argmax(-1)
    p = np.stack([pred["ini"][primeros].cpu().numpy(), pred["fin"][ultimos].cpu().numpy(), cap.cpu().numpy()], 1)
    v = np.stack([split.y["ini"][primeros].cpu().numpy(), split.y["fin"][ultimos].cpu().numpy(),
                  split.y["cap"][primeros].cpu().numpy()], 1)
    modelo.train()
    return perdidas, p, v


# carga un checkpoint de scripts/rnn.py; devuelve el modelo y su shift
def cargar(ruta, disp):
    ck = torch.load(ruta, map_location=disp)
    c = ck["config"]
    m = RNNMultitarea(np.load(EMB), c["h"], c["capas"], c["dropout"], c["bidireccional"], c["proyeccion"], c["cabezas"])
    faltan = m.load_state_dict(ck["modelo"], strict=False).missing_keys
    assert faltan in ([], ["emb.weight"])
    return m.to(disp).eval(), c.get("k", 0)


# dónde queda cada palabra del conjunto común (el del RF) en la salida de evaluar
def indices_muestra_rf(split, nombre="val"):
    meta = pd.read_parquet(M.RF_DIR / f"{nombre}_palabras.parquet")
    pos = {v: i for i, v in enumerate(split.ids_ventana)}
    ventana = np.array([pos[i] for i in meta["id"]])
    return split.off_palabras[ventana] + meta["palabra_idx"].to_numpy(), meta