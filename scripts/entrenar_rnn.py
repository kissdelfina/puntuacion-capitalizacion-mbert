# Entrenamiento simple de la RNN: lee las ventanas tokenizadas, entrena con las 3 tareas a la vez
# y guarda el modelo de la época con mejor F1 promedio en val.
import argparse
import os

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

DATOS = "data/processed/tokens"
EMBEDDINGS = "data/processed/mbert_word_embeddings.npy"


class Ventanas(Dataset):
    def __init__(self, archivo):
        t = pq.read_table(archivo, columns=["token_ids", "palabra_idx", "ini", "fin", "cap"])
        self.ids = t.column("token_ids").to_pylist()
        self.palabras = t.column("palabra_idx").to_pylist()
        self.ini = t.column("ini").to_pylist()
        self.fin = t.column("fin").to_pylist()
        self.cap = t.column("cap").to_pylist()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        p = torch.tensor(self.palabras[i])
        # primer y último token de cada palabra
        primero = torch.ones(len(p), dtype=torch.bool)
        primero[1:] = p[1:] != p[:-1]
        ultimo = torch.ones(len(p), dtype=torch.bool)
        ultimo[:-1] = primero[1:]
        return (torch.tensor(self.ids[i]), torch.tensor(self.ini[i]).long(), torch.tensor(self.fin[i]).long(),
                torch.tensor(self.cap[i]).long(), primero, ultimo)


def juntar(lote):
    ids, ini, fin, cap, primero, ultimo = zip(*lote)
    largos = torch.tensor([len(x) for x in ids])
    pad = lambda xs: pad_sequence(xs, batch_first=True)
    return pad(ids), largos, pad(ini), pad(fin), pad(cap), pad(primero), pad(ultimo)


class RNN(nn.Module):
    def __init__(self, embeddings, h, capas, dropout, bidireccional):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(embeddings), freeze=True, padding_idx=0)
        self.lstm = nn.LSTM(embeddings.shape[1], h, num_layers=capas, batch_first=True, dropout=dropout if capas > 1 else 0,
                            bidirectional=bidireccional)
        self.drop = nn.Dropout(dropout)
        salida = 2 * h if bidireccional else h
        self.ini = nn.Linear(salida, 2)
        self.fin = nn.Linear(salida, 4)
        self.cap = nn.Linear(salida, 4)

    def forward(self, x, largos):
        e = pack_padded_sequence(self.emb(x), largos, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(e)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        h = self.drop(h)
        return self.ini(h), self.fin(h), self.cap(h)


# F1 macro por palabra: ¿ del primer token, signo final y capitalización del último
def evaluar(modelo, datos, disp):
    modelo.eval()
    verdad = {"ini": [], "fin": [], "cap": []}
    pred = {"ini": [], "fin": [], "cap": []}
    perdida, n = 0, 0
    with torch.no_grad():
        for x, largos, ini, fin, cap, primero, ultimo in datos:
            x, ini, fin, cap = x.to(disp), ini.to(disp), fin.to(disp), cap.to(disp)
            primero, ultimo = primero.to(disp), ultimo.to(disp)
            z_ini, z_fin, z_cap = modelo(x, largos)
            validos = x != 0
            perdida += (F.cross_entropy(z_ini[primero], ini[primero]) + F.cross_entropy(z_fin[ultimo], fin[ultimo])
                        + F.cross_entropy(z_cap[validos], cap[validos])).item()
            n += 1
            for tarea, z, y, m in [("ini", z_ini, ini, primero), ("fin", z_fin, fin, ultimo), ("cap", z_cap, cap, ultimo)]:
                verdad[tarea].append(y[m].cpu())
                pred[tarea].append(z[m].argmax(-1).cpu())
    modelo.train()
    f1 = {t: float(f1_score(torch.cat(verdad[t]), torch.cat(pred[t]), average="macro")) for t in verdad}
    f1["promedio"] = sum(f1.values()) / 3
    return perdida / n, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--capas", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--bidireccional", action="store_true")
    ap.add_argument("--pesos-ini", type=float, nargs=2, default=[1, 1])
    ap.add_argument("--pesos-fin", type=float, nargs=4, default=[1, 1, 1, 1])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epocas", type=int, default=15)
    a = ap.parse_args()

    torch.manual_seed(2026)
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    train = DataLoader(Ventanas(f"{DATOS}/train.parquet"), batch_size=a.batch, shuffle=True, collate_fn=juntar)
    val = DataLoader(Ventanas(f"{DATOS}/val.parquet"), batch_size=1024, collate_fn=juntar)
    print(f"train: {len(train.dataset)} ventanas, val: {len(val.dataset)} ventanas, {disp}")

    modelo = RNN(np.load(EMBEDDINGS), a.h, a.capas, a.dropout, a.bidireccional).to(disp)
    opt = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    pesos_ini = torch.tensor(a.pesos_ini, dtype=torch.float, device=disp)
    pesos_fin = torch.tensor(a.pesos_fin, dtype=torch.float, device=disp)

    os.makedirs(f"data/modelos/{a.nombre}", exist_ok=True)
    mejor = 0
    for epoca in range(1, a.epocas + 1):
        total, n = 0, 0
        for x, largos, ini, fin, cap, primero, ultimo in train:
            x, ini, fin, cap = x.to(disp), ini.to(disp), fin.to(disp), cap.to(disp)
            primero, ultimo = primero.to(disp), ultimo.to(disp)
            z_ini, z_fin, z_cap = modelo(x, largos)
            validos = x != 0
            perdida = (F.cross_entropy(z_ini[primero], ini[primero], weight=pesos_ini)
                       + F.cross_entropy(z_fin[ultimo], fin[ultimo], weight=pesos_fin)
                       + F.cross_entropy(z_cap[validos], cap[validos]))
            opt.zero_grad()
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            total += perdida.item()
            n += 1

        perdida_val, f1 = evaluar(modelo, val, disp)
        print(f"época {epoca}: pérdida train {total / n:.4f}, val {perdida_val:.4f} | F1 ini {f1['ini']:.4f}, "
              f"fin {f1['fin']:.4f}, cap {f1['cap']:.4f}, promedio {f1['promedio']:.4f}")
        if f1["promedio"] > mejor:
            mejor = f1["promedio"]
            # la tabla de embeddings no se guarda, es la de mBERT y no se entrena
            pesos = {k: v for k, v in modelo.state_dict().items() if k != "emb.weight"}
            torch.save({"modelo": pesos, "config": vars(a), "epoca": epoca, "f1": f1},
                       f"data/modelos/{a.nombre}/mejor.pt")
            print("  mejor hasta ahora, guardado")

    print(f"mejor F1 promedio en val: {mejor:.4f}")


if __name__ == "__main__":
    main()
