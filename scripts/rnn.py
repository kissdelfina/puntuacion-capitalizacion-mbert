# Entrena la RNN multitarea (modelos b y c). Ejemplos:
#   uv run python scripts/rnn.py --nombre prueba --escala 0.05 --epocas 1
#   uv run python scripts/rnn.py --nombre birnn --bidireccional --capas 3 --h 512 --dropout 0.4 --paciencia 0
# Los pesos quedan en data/modelos/<nombre>/ y los resultados en resultados/rnn/<nombre>/.
# El mejor modelo se elige por F1 en todo val.
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from tp2 import metricas as M
from tp2.rnn import (
    EMB,
    MODELOS,
    N_CLASES,
    RAIZ,
    TAREAS,
    RNNMultitarea,
    Split,
    evaluar,
    indices_muestra_rf,
    recortar,
    regla_cap,
)

RESULTADOS = RAIZ / "resultados" / "rnn"
# al final de cada época se evalúa también una muestra fija de train
FRACCION_MUESTRA_TRAIN = 1 / 50
SEMILLA_MUESTRA = 2026


# pesos de clase de la pérdida: los pasados a mano, o (1/frecuencia)^alfa, o ninguno si alfa es 0
def pesos_de_clase(split, alfa, a_mano=None):
    a_mano = a_mano or {}
    mascaras = {"ini": split.primero, "fin": split.ultimo, "cap": torch.ones_like(split.primero)}
    pesos = {}
    for t in TAREAS:
        if a_mano.get(t):
            pesos[t] = torch.tensor(a_mano[t], dtype=torch.float32, device=split.ids.device)
        elif alfa:
            frec = torch.bincount(split.y[t][mascaras[t]], minlength=N_CLASES[t]).double()
            w = (frec.sum() / frec.clamp(min=1)) ** alfa
            pesos[t] = (w / w.mean()).float()
        else:
            pesos[t] = None
    return pesos


# reportes del mejor modelo en el conjunto común y en todo val
def reportar(dir_res, nombre, p, v, pos_rf, meta_rf, corpus_val, palabras_train, notas=""):
    p_rf, v_rf = p[pos_rf], meta_rf[TAREAS].to_numpy()
    assert (v[pos_rf] == v_rf).all()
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
    print(f"mejor: F1 promedio {salida['val']['promedio']:.4f} en el conjunto común, "
          f"{salida['val_completo']['promedio']:.4f} en todo val")
    return salida["val"], salida["val_completo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--capas", type=int, default=1)
    ap.add_argument("--bidireccional", action="store_true")
    ap.add_argument("--proyeccion", type=int, default=0)
    ap.add_argument("--cabezas", default="lineal", choices=["lineal", "mlp"])
    ap.add_argument("--k", type=int, default=0, help="shift: la salida del token t sale al leer el t+k")
    ap.add_argument("--alfa", type=float, default=0.0)
    ap.add_argument("--pesos-ini", type=float, nargs=2)
    ap.add_argument("--pesos-fin", type=float, nargs=4)
    ap.add_argument("--lambdas", type=float, nargs=3, default=[1, 1, 1])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-emb", type=float, default=0, help="0 = embeddings congelados")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--paciencia", type=int, default=3, help="0 = sin early stopping")
    ap.add_argument("--escala", type=float, default=1.0, help="fracción de train, para probar")
    ap.add_argument("--desde", help="sigue desde el último checkpoint de otra corrida")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--notas", default="")
    ap.add_argument("--sin-epocas", action="store_true")
    args = ap.parse_args()
    args.regla_cap = regla_cap(args.bidireccional)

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
    corpus_val = np.repeat(val.corpus, np.diff(val.off_palabras))
    print(f"datos en {time.time() - t0:.0f} s, train {train.n:,} ventanas ({train.n_tokens:,} tokens), "
          f"val {val.n:,}, muestra de train {len(muestra_train):,} ventanas, {disp}")

    modelo = RNNMultitarea(np.load(EMB), args.h, args.capas, args.dropout, args.bidireccional,
                           args.proyeccion, args.cabezas).to(disp)
    # con --lr-emb la tabla de mBERT también se entrena, con su propio lr
    modelo.emb.weight.requires_grad_(args.lr_emb > 0)
    red = [p for n, p in modelo.named_parameters() if p.requires_grad and n != "emb.weight"]
    grupos = [{"params": red}] + ([{"params": [modelo.emb.weight], "lr": args.lr_emb}] if args.lr_emb > 0 else [])
    opt = torch.optim.AdamW(grupos, lr=args.lr, weight_decay=args.weight_decay)
    if args.desde:
        ck = torch.load(MODELOS / args.desde / "ultimo.pt", map_location=disp)
        faltan = modelo.load_state_dict(ck["modelo"], strict=False).missing_keys
        assert faltan in ([], ["emb.weight"])
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:
            g["lr"] = args.lr
    pesos = pesos_de_clase(train, args.alfa, {"ini": args.pesos_ini, "fin": args.pesos_fin})
    print("pesos de clase: " + ", ".join(f"{t} {'uniformes' if w is None else [round(x, 3) for x in w.tolist()]}"
                                         for t, w in pesos.items()))
    lam = dict(zip(TAREAS, args.lambdas))
    unica = [t for t in TAREAS if lam[t] > 0]
    criterio = unica[0] if len(unica) == 1 else "promedio"
    n_param = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"{n_param:,} parámetros entrenables, criterio: F1 {criterio}")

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
                print(f"  época {epoca}, batch {i}/{len(lotes)}, {time.time() - t_ep:.0f} s, "
                      f"pérdida {sum(suma[t] / max(cuenta[t], 1) for t in TAREAS):.4f}")
        t_train = time.time() - t_ep

        fila = {"epoca": epoca, "lr": opt.param_groups[0]["lr"], "segundos_train": round(t_train, 1)}
        fila["train_perdida"] = sum(suma[t] / max(cuenta[t], 1) for t in TAREAS)
        fila.update({f"train_perdida_{t}": suma[t] / max(cuenta[t], 1) for t in TAREAS})
        pm, p, v = evaluar(modelo, train, args.k, muestra_train)
        fila["trainm_perdida"] = pm["total"]
        fila.update({f"trainm_f1_{t}": f for t, f in M.f1_tareas(v, p).items()})
        pv, p, v = evaluar(modelo, val, args.k)
        fila["val_perdida"] = pv["total"]
        fila.update({f"val_perdida_{t}": pv[t] for t in TAREAS})
        p_rf, v_rf = p[pos_rf], v[pos_rf]
        assert (v_rf == meta_rf[TAREAS].to_numpy()).all()
        f1 = M.f1_tareas(v_rf, p_rf)
        fila.update({f"val_f1_{t}": f for t, f in f1.items()})
        f1_completo = M.f1_tareas(v, p)
        fila.update({f"valcompleto_f1_{t}": f for t, f in f1_completo.items()})
        fila["segundos"] = round(time.time() - t_ep, 1)

        actual = f1_completo[criterio]
        fila["mejor"] = int(actual > mejor)
        # la tabla congelada no se guarda (es la de mBERT); la entrenada sí
        pesos_modelo = {n: p for n, p in modelo.state_dict().items() if n != "emb.weight" or args.lr_emb > 0}
        estado = {"modelo": pesos_modelo, "opt": opt.state_dict(), "epoca": epoca, "config": vars(args)}
        torch.save(estado, dir_mod / "ultimo.pt")
        if not args.sin_epocas:
            torch.save({"modelo": pesos_modelo, "epoca": epoca, "config": vars(args)}, dir_mod / f"epoca_{epoca:02d}.pt")
        if actual > mejor:
            mejor, sin_mejora = actual, 0
            mejor_pred, v_completo = p.astype(np.int8), v.astype(np.int8)
            torch.save(estado, dir_mod / "mejor.pt")
        else:
            sin_mejora += 1
        historial.append(fila)
        pd.DataFrame(historial).to_csv(dir_res / "historial.csv", index=False, float_format="%.5f")
        print(f"época {epoca}: val F1 ini {f1['ini']:.4f}, fin {f1['fin']:.4f}, cap {f1['cap']:.4f}, "
              f"promedio {f1['promedio']:.4f}, todo val {f1_completo['promedio']:.4f}, "
              f"pérdida train {fila['train_perdida']:.4f} / val {pv['total']:.4f}, {fila['segundos']:.0f} s")
        if args.paciencia and sin_mejora >= args.paciencia:
            print(f"early stopping: {args.paciencia} épocas sin mejorar")
            break

    reportar(dir_res, args.nombre, mejor_pred, v_completo, pos_rf, meta_rf, corpus_val, train.n_palabras,
             args.notas)
    print(f"mejor: F1 {criterio} en todo val {mejor:.4f}, total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
