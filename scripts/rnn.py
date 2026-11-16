"""RNN multitarea (modelos b y c): embedding de mBERT (congelado, o ajustado con --lr-emb) -> [proyección] ->
LSTM (uni o bidireccional) -> 3 cabezas, lineales o MLP (ver docs/plan_RNN_uni.md y docs/plan_biRNN.md).

    uv run python scripts/rnn.py --nombre prueba --escala 0.05 --epocas 1          # prueba del pipeline
    uv run python scripts/rnn.py --nombre c0_lr1e-3 --lr 1e-3 --epocas 3 --paciencia 0 --sin-plateau
    uv run python scripts/rnn.py --nombre c1_base --desde c0_lr1e-3                 # sigue desde otro modelo
    uv run python scripts/rnn.py --nombre B4 --bidireccional --capas 2 --proyeccion 256 --cabezas mlp --dropout 0
    (las corridas B0–B6 de la bidireccional las corre en cadena scripts/correr_birnn.py)

Entrada: data/processed/tokens/{train,val}.parquet, data/processed/mbert_word_embeddings.npy y el conjunto común de
evaluación (data/processed/rf/val_palabras.parquet, lo genera scripts/armar_rf.py).
Salida:
    data/modelos/{nombre}/{mejor,ultimo}.pt          checkpoints (no van al repo)
    data/modelos/{nombre}/epoca_NN.pt                pesos de cada época, para reevaluar (--sin-epocas: no)
    resultados/rnn/{nombre}/config.json              hiperparámetros
    resultados/rnn/{nombre}/historial.csv            una fila por época: pérdidas y F1 de train, muestra de train y val
                                                     (val_f1_*: conjunto común; valcompleto_f1_*: todo val;
                                                     *_cap_{primero,ultimo,promedio} y *_promedio_{...}: cap con
                                                     cada una de las tres reglas, para comparar)
    resultados/rnn/{nombre}/{f1_por_clase,por_corpus}.csv, confusion.json, reporte.txt   del mejor modelo, en el
                                                     conjunto común; *_completo.* lo mismo en todo val
    resultados/modelos.csv                           dos filas por modelo: split "val" (conjunto común) y
                                                     "val_completo" (metricas.registrar)

El mejor modelo (y el plateau y el early stopping) se guía por el F1 en **todo val** (~10 M palabras, mucho menos
ruidoso); de esa misma época se registra también el F1 en el conjunto común (~200 mil palabras), que es contra el
que se compara con RF. Hasta el 14/11 se elegía con el conjunto común: `scripts/reelegir_epoca.py` vuelve a elegir
la época de esas corridas con todo val, a partir de los `epoca_NN.pt`.

De token a palabra: `¿` del primer token y el signo final del último (las cabezas se entrenan solo ahí); la
capitalización, que se entrena en todos los tokens, del último en la unidireccional y del promedio de todos en la
bidireccional (`regla_cap`). Hasta el 13/11 salía del primer token: en la unidireccional eso le costaba ~0,17 de F1
de capitalización en todo val, porque el primer token todavía no leyó el resto de la palabra.

Los datos se cargan enteros en la GPU como arreglos planos (un token por posición) y cada batch se arma con índices,
sin DataLoader. Las pérdidas que se registran son la entropía cruzada sin pesos de clase (comparables entre corridas);
la que se optimiza usa los pesos de clase (alfa) y los lambda.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import metricas as M  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
TOKENS = RAIZ / "data" / "processed" / "tokens"
EMB = RAIZ / "data" / "processed" / "mbert_word_embeddings.npy"
MODELOS = RAIZ / "data" / "modelos"
RESULTADOS = RAIZ / "resultados" / "rnn"
TAREAS = M.TAREAS
N_CLASES = {"ini": 2, "fin": 4, "cap": 4}
FRACCION_MUESTRA_TRAIN = 1 / 50   # ventanas de train que se evalúan al final de cada época (misma en todas las corridas)
SEMILLA_MUESTRA = 2026


# ---------------------------------------------------------------- datos

class Split:
    """Un split en la GPU: arreglos planos por token y offsets por ventana."""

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
        assert (n_pal == t.column("n_palabras").to_numpy()).all(), "palabra_idx no coincide con n_palabras"

        self.n = t.num_rows
        self.n_tokens = len(pidx)
        self.n_palabras = int(n_pal.sum())
        self.largos_np = np.diff(offsets)
        self.off_palabras = np.r_[0, np.cumsum(n_pal)]               # primera palabra (global) de cada ventana
        d = dispositivo
        self.offsets = torch.from_numpy(offsets[:-1]).to(d)
        self.largos = torch.from_numpy(self.largos_np).to(d)
        self.ids = torch.from_numpy(plano["token_ids"].astype(np.int64)).to(d)
        self.y = {k: torch.from_numpy(plano[k].astype(np.int64)).to(d) for k in TAREAS}
        self.primero = torch.from_numpy(primero).to(d)
        self.ultimo = torch.from_numpy(ultimo).to(d)

    def batch(self, idx, k):
        """Batch con padding a la derecha + k [PAD] extra (shift). Devuelve entrada (B, T+k), etiquetas y máscaras
        (B, T) e índices planos de cada posición válida."""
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

    def batches(self, tam, rng=None, por_bloque=50):
        """Índices de ventanas agrupadas por largo. Con `rng`: orden al azar (mezcla, ordena por largo dentro de
        bloques de `por_bloque` batches y mezcla los batches)."""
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


# ---------------------------------------------------------------- modelo

class RNNMultitarea(nn.Module):
    """Embedding congelado -> [proyección] -> LSTM/GRU (uni o bidireccional) -> dropout -> 3 cabezas (lineales o MLP)."""

    def __init__(self, E, h=256, capas=1, dropout=0.2, celda="lstm", bidireccional=False, proyeccion=0,
                 cabezas="lineal"):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True, padding_idx=0)
        d_in = E.shape[1]
        self.proy = None
        if proyeccion:
            self.proy = nn.Sequential(nn.Linear(d_in, proyeccion), nn.LayerNorm(proyeccion))
            d_in = proyeccion
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[celda]
        self.bidireccional = bidireccional
        self.rnn = rnn(d_in, h, num_layers=capas, batch_first=True, bidirectional=bidireccional,
                       dropout=dropout if capas > 1 else 0)
        self.drop = nn.Dropout(dropout)
        d_out = 2 * h if bidireccional else h
        if cabezas == "mlp":
            self.cabezas = nn.ModuleDict({t: nn.Sequential(nn.Linear(d_out, h), nn.ReLU(), nn.Dropout(dropout),
                                                           nn.Linear(h, N_CLASES[t])) for t in TAREAS})
        else:
            self.cabezas = nn.ModuleDict({t: nn.Linear(d_out, N_CLASES[t]) for t in TAREAS})

    def forward(self, x, largos=None):
        """`largos`: tokens reales de cada ventana (incluido el shift). Hace falta en la bidireccional: la dirección
        hacia atrás no puede empezar leyendo el padding."""
        e = self.emb(x)
        if self.proy is not None:
            e = self.proy(e)
        if self.bidireccional:
            empaquetado = nn.utils.rnn.pack_padded_sequence(e, largos.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.rnn(empaquetado)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        else:
            h, _ = self.rnn(e)
        h = self.drop(h)
        return {t: c(h) for t, c in self.cabezas.items()}


def recortar(logits, k, T):
    """Salidas de las posiciones k..k+T-1: la del token t sale después de leer el token t+k."""
    return {t: z[:, k:k + T] for t, z in logits.items()}


def pesos_de_clase(split, alfa, a_mano=None):
    """Peso de cada clase en la pérdida de cada tarea. `a_mano` = {tarea: [peso de cada clase]} (--pesos-ini/fin/cap)
    manda sobre `alfa` en esa tarea; sin ninguno de los dos, None (pesos uniformes). La entropía cruzada con pesos
    divide por la suma de los pesos del batch, así que lo que importa es la proporción entre clases: `1 2 1 1` en fin
    es "cada coma cuenta el doble que cualquier otra palabra"."""
    a_mano = a_mano or {}
    mascaras = {"ini": split.primero, "fin": split.ultimo, "cap": torch.ones_like(split.primero)}
    pesos = {}
    for t in TAREAS:
        if a_mano.get(t):
            assert len(a_mano[t]) == N_CLASES[t], f"--pesos-{t}: hacen falta {N_CLASES[t]} pesos"
            pesos[t] = torch.tensor(a_mano[t], dtype=torch.float32, device=split.ids.device)
        elif alfa:
            frec = torch.bincount(split.y[t][mascaras[t]], minlength=N_CLASES[t]).double()
            w = (frec.sum() / frec.clamp(min=1)) ** alfa
            pesos[t] = (w / w.mean()).float()
        else:
            pesos[t] = None
    return pesos


# ---------------------------------------------------------------- evaluación

def regla_cap(bidireccional):
    """De qué tokens sale la capitalización de una palabra (la única tarea que se entrena en todos sus tokens):
    en la unidireccional, del **último** (el único que ya leyó la palabra entera); en la bidireccional, del
    **promedio** de las probabilidades de todos (cualquiera ya la vio entera, y promediar saca el ruido). `¿` sale
    siempre del primer token y el signo final del último: ahí se entrenan esas cabezas."""
    return "promedio" if bidireccional else "ultimo"


@torch.no_grad()
def evaluar(modelo, split, k, idx=None, tam=1024):
    """Pérdida (CE sin pesos) por tarea y predicciones por palabra de las ventanas `idx` (todas si es None): `ini` del
    primer token, `fin` del último y `cap` según `regla_cap`. Devuelve (perdidas, pred, verdad, caps), con
    `caps` = {regla: cap de cada palabra} con las tres reglas (`primero`, `ultimo`, `promedio`), para comparar."""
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
    palabra = torch.cumsum(split.primero.long(), 0) - 1                # palabra (global) de cada token
    por_palabra = torch.zeros(int(palabra[-1]) + 1, prob_cap.shape[1], device=disp).index_add_(0, palabra, prob_cap)
    caps = {"primero": pred["cap"][primeros].cpu().numpy(), "ultimo": pred["cap"][ultimos].cpu().numpy(),
            "promedio": por_palabra[palabra[primeros]].argmax(-1).cpu().numpy()}   # suma y promedio: mismo argmax
    p = np.stack([pred["ini"][primeros].cpu().numpy(), pred["fin"][ultimos].cpu().numpy(),
                  caps[regla_cap(modelo.bidireccional)]], 1)
    v = np.stack([split.y["ini"][primeros].cpu().numpy(), split.y["fin"][ultimos].cpu().numpy(),
                  split.y["cap"][primeros].cpu().numpy()], 1)
    modelo.train()
    return perdidas, p, v, caps


def indices_muestra_rf(split):
    """Posición (en el orden de palabras de `evaluar` sobre todo el split) de cada palabra del conjunto común."""
    archivo = M.RF_DIR / "val_palabras.parquet"
    if not archivo.exists():
        sys.exit(f"falta {archivo} (el conjunto común de evaluación): generarlo con `uv run python scripts/armar_rf.py`")
    meta = pd.read_parquet(archivo)
    pos = {v: i for i, v in enumerate(split.ids_ventana)}
    ventana = np.array([pos[i] for i in meta["id"]])
    return split.off_palabras[ventana] + meta["palabra_idx"].to_numpy(), meta


def reportar(dir_res, nombre, p, v, pos_rf, meta_rf, corpus_val, palabras_train, notas=""):
    """Reportes del mejor modelo a partir de sus predicciones por palabra en todo val (`p`, `v`, de `evaluar`): en
    el conjunto común (f1_por_clase.csv, por_corpus.csv, reporte.txt, confusion.json) y en todo val (los mismos con
    `_completo`), y las dos filas de resultados/modelos.csv. Devuelve (F1 común, F1 todo val)."""
    p_rf, v_rf = p[pos_rf], meta_rf[TAREAS].to_numpy()
    assert (v[pos_rf] == v_rf).all(), "el conjunto común no coincide con las etiquetas de val"
    salida = {}
    for sufijo, pp, vv, corpus, split in (("", p_rf, v_rf, meta_rf["corpus"], "val"),
                                          ("_completo", p, v, corpus_val, "val_completo")):
        f1 = M.f1_tareas(vv, pp)
        M.f1_por_clase(vv, pp).to_csv(dir_res / f"f1_por_clase{sufijo}.csv", float_format="%.4f")
        M.por_grupo(vv, pp, corpus).to_csv(dir_res / f"por_corpus{sufijo}.csv", float_format="%.4f")
        (dir_res / f"reporte{sufijo}.txt").write_text(M.reporte(vv, pp))
        conf = {t: m.round(4).tolist() for t, m in M.matrices_confusion(vv, pp).items()}
        (dir_res / f"confusion{sufijo}.json").write_text(json.dumps(conf))
        M.registrar(f"RNN {nombre}", f1, split=split, palabras_train=palabras_train, notebook="scripts/rnn.py",
                    notas=notas)
        salida[split] = f1
    print(f"mejor: F1 promedio {salida['val']['promedio']:.4f} en el conjunto común · "
          f"{salida['val_completo']['promedio']:.4f} en todo val", flush=True)
    return salida["val"], salida["val_completo"]


# ---------------------------------------------------------------- entrenamiento

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--capas", type=int, default=1)
    ap.add_argument("--celda", default="lstm", choices=["lstm", "gru"])
    ap.add_argument("--bidireccional", action="store_true")
    ap.add_argument("--proyeccion", type=int, default=0, help="Linear 768->D + LayerNorm antes de la RNN (0 = no)")
    ap.add_argument("--cabezas", default="lineal", choices=["lineal", "mlp"])
    ap.add_argument("--k", type=int, default=0, help="shift: la salida del token t sale al leer el t+k")
    ap.add_argument("--alfa", type=float, default=0.0, help="pesos de clase (1/frecuencia)^alfa")
    ap.add_argument("--pesos-ini", type=float, nargs=2, metavar=("NADA", "¿"), help="pesos de clase a mano (ini)")
    ap.add_argument("--pesos-fin", type=float, nargs=4, metavar=("NADA", "COMA", "PUNTO", "PREG"),
                    help="pesos de clase a mano (fin), p. ej. 1 2 1 1: la coma cuenta el doble")
    ap.add_argument("--pesos-cap", type=float, nargs=4, metavar=("C0", "C1", "C2", "C3"), help="pesos de clase a mano (cap)")
    ap.add_argument("--lambdas", type=float, nargs=3, default=[1, 1, 1], metavar=("INI", "FIN", "CAP"))
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-emb", type=float, default=0, help="lr de la tabla de embeddings (0 = congelada)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--paciencia", type=int, default=3, help="0 = sin early stopping")
    ap.add_argument("--sin-plateau", action="store_true", help="sin ReduceLROnPlateau")
    ap.add_argument("--escala", type=float, default=1.0, help="fracción de ventanas de train (pruebas)")
    ap.add_argument("--desde", help="nombre de otra corrida: sigue desde su último checkpoint")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--notas", default="")
    ap.add_argument("--sin-epocas", action="store_true", help="no guarda los pesos de cada época (epoca_NN.pt)")
    args = ap.parse_args()
    args.regla_cap = regla_cap(args.bidireccional)   # queda en config.json

    torch.manual_seed(args.semilla)
    rng = np.random.default_rng(args.semilla)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dir_mod, dir_res = MODELOS / args.nombre, RESULTADOS / args.nombre
    dir_mod.mkdir(parents=True, exist_ok=True)
    dir_res.mkdir(parents=True, exist_ok=True)
    (dir_res / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    t0 = time.time()
    train = Split("train", disp, args.escala, args.semilla)
    val = Split("val", disp)
    muestra_train = train.submuestra(FRACCION_MUESTRA_TRAIN, SEMILLA_MUESTRA)
    pos_rf, meta_rf = indices_muestra_rf(val)
    corpus_val = np.repeat(val.corpus, np.diff(val.off_palabras))   # corpus de cada palabra de val, en orden
    print(f"datos en {time.time() - t0:.0f} s · train {train.n:,} ventanas ({train.n_tokens:,} tokens) · "
          f"val {val.n:,} · muestra de train {len(muestra_train):,} ventanas · {disp}", flush=True)

    modelo = RNNMultitarea(np.load(EMB), args.h, args.capas, args.dropout, args.celda, args.bidireccional,
                           args.proyeccion, args.cabezas).to(disp)
    modelo.emb.weight.requires_grad_(args.lr_emb > 0)   # con --lr-emb la tabla de mBERT se ajusta, con su propio lr
    red = [p for n, p in modelo.named_parameters() if p.requires_grad and n != "emb.weight"]
    grupos = [{"params": red}] + ([{"params": [modelo.emb.weight], "lr": args.lr_emb}] if args.lr_emb > 0 else [])
    opt = torch.optim.AdamW(grupos, lr=args.lr, weight_decay=args.weight_decay)
    if args.desde:
        ck = torch.load(MODELOS / args.desde / "ultimo.pt", map_location=disp)
        faltan = modelo.load_state_dict(ck["modelo"], strict=False).missing_keys
        assert faltan in ([], ["emb.weight"]), faltan
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:
            g["lr"] = args.lr
    plateau = None if args.sin_plateau else torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", 0.5, patience=1)
    pesos = pesos_de_clase(train, args.alfa, {"ini": args.pesos_ini, "fin": args.pesos_fin, "cap": args.pesos_cap})
    print("pesos de clase: " + " · ".join(f"{t} {'uniformes' if w is None else [round(x, 3) for x in w.tolist()]}"
                                         for t, w in pesos.items()), flush=True)
    lam = dict(zip(TAREAS, args.lambdas))
    unica = [t for t in TAREAS if lam[t] > 0]
    criterio = unica[0] if len(unica) == 1 else "promedio"
    n_param = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"{n_param:,} parámetros entrenables · criterio: F1 {criterio}", flush=True)

    historial, mejor, sin_mejora = [], -1.0, 0
    for epoca in range(1, args.epocas + 1):
        t_ep = time.time()
        suma = {t: 0.0 for t in TAREAS}
        cuenta = {t: 0 for t in TAREAS}
        lotes = train.batches(args.batch, rng)
        for i, b in enumerate(lotes, 1):
            x, y, m, _, valido = train.batch(b, args.k)
            z = recortar(modelo(x, valido.sum(1) + args.k), args.k, y["ini"].shape[1])
            perdida = 0
            for t in TAREAS:
                zt, yt = z[t][m[t]], y[t][m[t]]
                if lam[t] > 0:
                    perdida = perdida + lam[t] * F.cross_entropy(zt, yt, weight=pesos[t])
                with torch.no_grad():
                    n = int(m[t].sum())
                    suma[t] += F.cross_entropy(zt, yt, reduction="sum").item() if n else 0.0
                    cuenta[t] += n
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            if i % 500 == 0 or i == len(lotes):
                print(f"  época {epoca} · batch {i}/{len(lotes)} · {time.time() - t_ep:.0f} s · "
                      f"pérdida {sum(suma[t] / max(cuenta[t], 1) for t in TAREAS):.4f}", flush=True)
        t_train = time.time() - t_ep

        fila = {"epoca": epoca, "lr": opt.param_groups[0]["lr"], "segundos_train": round(t_train, 1)}
        fila["train_perdida"] = sum(suma[t] / max(cuenta[t], 1) for t in TAREAS)
        fila.update({f"train_perdida_{t}": suma[t] / max(cuenta[t], 1) for t in TAREAS})
        pm, p, v, _ = evaluar(modelo, train, args.k, muestra_train)
        fila["trainm_perdida"] = pm["total"]
        fila.update({f"trainm_f1_{t}": f for t, f in M.f1_tareas(v, p).items()})
        pv, p, v, caps = evaluar(modelo, val, args.k)
        fila["val_perdida"] = pv["total"]
        fila.update({f"val_perdida_{t}": pv[t] for t in TAREAS})
        p_rf, v_rf = p[pos_rf], v[pos_rf]
        assert (v_rf == meta_rf[TAREAS].to_numpy()).all(), "el conjunto común no coincide con las etiquetas de val"
        f1 = M.f1_tareas(v_rf, p_rf)
        fila.update({f"val_f1_{t}": f for t, f in f1.items()})
        f1_completo = M.f1_tareas(v, p)
        fila.update({f"valcompleto_f1_{t}": f for t, f in f1_completo.items()})
        for col, pos in (("val", pos_rf), ("valcompleto", slice(None))):   # las tres reglas de cap, para comparar
            for regla, c in caps.items():
                f1_r = M.f1_tarea(v[pos, 2], c[pos], "cap")
                fila[f"{col}_f1_cap_{regla}"] = f1_r
                fila[f"{col}_f1_promedio_{regla}"] = (fila[f"{col}_f1_ini"] + fila[f"{col}_f1_fin"] + f1_r) / 3
        fila["segundos"] = round(time.time() - t_ep, 1)

        actual = f1_completo[criterio]   # todo val (antes: el conjunto común)
        fila["mejor"] = int(actual > mejor)
        # la tabla congelada no se guarda (es la de mBERT); la entrenada sí
        pesos_modelo = {n: p for n, p in modelo.state_dict().items() if n != "emb.weight" or args.lr_emb > 0}
        estado = {"modelo": pesos_modelo, "opt": opt.state_dict(), "epoca": epoca, "config": vars(args)}
        torch.save(estado, dir_mod / "ultimo.pt")
        if not args.sin_epocas:   # solo los pesos (sin el optimizador): para poder reevaluar cualquier época
            torch.save({"modelo": pesos_modelo, "epoca": epoca, "config": vars(args)}, dir_mod / f"epoca_{epoca:02d}.pt")
        if actual > mejor:
            mejor, sin_mejora = actual, 0
            mejor_pred, v_completo = p.astype(np.int8), v.astype(np.int8)
            torch.save(estado, dir_mod / "mejor.pt")
        else:
            sin_mejora += 1
        historial.append(fila)
        pd.DataFrame(historial).to_csv(dir_res / "historial.csv", index=False, float_format="%.5f")
        print(f"época {epoca}: val F1 ini {f1['ini']:.4f} · fin {f1['fin']:.4f} · cap {f1['cap']:.4f} "
              f"(primer token {fila['val_f1_cap_primero']:.4f}, último {fila['val_f1_cap_ultimo']:.4f}, "
              f"promedio {fila['val_f1_cap_promedio']:.4f}) · "
              f"promedio {f1['promedio']:.4f} · todo val {f1_completo['promedio']:.4f} · "
              f"pérdida train {fila['train_perdida']:.4f} / val {pv['total']:.4f} · {fila['segundos']:.0f} s", flush=True)
        if plateau:
            plateau.step(actual)
        if args.paciencia and sin_mejora >= args.paciencia:
            print(f"early stopping: {args.paciencia} épocas sin mejorar", flush=True)
            break

    reportar(dir_res, args.nombre, mejor_pred, v_completo, pos_rf, meta_rf, corpus_val, train.n_palabras,
             args.notas)
    print(f"mejor: F1 {criterio} en todo val {mejor:.4f} · total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
