"""Corre en cadena las corridas B0–B6c de la RNN bidireccional (docs/plan_biRNN.md), una por una, y en cada paso se
queda con la mejor configuración (mayor F1 promedio en val) para la corrida siguiente.

    nohup uv run python scripts/correr_birnn.py > resultados/rnn/birnn_log.txt 2>&1 &    # todo, sin intervención
    uv run python scripts/correr_birnn.py --prueba                                        # prueba a escala chica

- Retoma: las corridas ya terminadas (tienen `f1_por_clase.csv`) no se repiten; si se corta, se vuelve a lanzar igual.
- Antes de cada corrida espera a que no haya otro `scripts/rnn.py` usando la GPU (otra sesión, por ejemplo).
- Estado (configuración elegida en cada paso y F1 de cada corrida): resultados/rnn/birnn_estado.json.
- Salida de cada corrida: resultados/rnn/{nombre}/log.txt, además de lo que escribe scripts/rnn.py.
- B7 (una sola tarea) no se corre acá: va al final, a mano, con la configuración final.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RNN = RAIZ / "scripts" / "rnn.py"
RESULTADOS = RAIZ / "resultados" / "rnn"
ESTADO = RESULTADOS / "birnn_estado.json"

BASE = {"bidireccional": True, "h": 256, "capas": 1, "proyeccion": 0, "cabezas": "lineal", "dropout": 0.0,
        "k": 0, "alfa": 0.0, "lr": 3e-3, "weight_decay": 1e-4}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def otras_corridas():
    """PIDs de otros procesos de entrenamiento (de cualquier sesión) que están usando la GPU."""
    r = subprocess.run(["pgrep", "-f", "python.*scripts/rnn.py --nombre"], capture_output=True, text=True)
    pids = []
    for p in r.stdout.split():
        try:   # solo intérpretes de Python, no shells cuyo comando menciona rnn.py (p. ej. el que lanzó esto)
            args = Path(f"/proc/{p}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if int(p) != os.getpid() and b"python" in Path(args[0].decode()).name.encode():
            pids.append(p)
    return pids


def esperar_gpu(esperar):
    avisado = False
    while esperar and otras_corridas():
        if not avisado:
            log("hay otra corrida usando la GPU; espero a que termine")
            avisado = True
        time.sleep(60)


def puntaje(nombre, ultima=False):
    """F1 promedio en val: el de la mejor época, o el de la última (B0, sin early stopping)."""
    h = pd.read_csv(RESULTADOS / nombre / "historial.csv")
    return float(h["val_f1_promedio"].iloc[-1] if ultima else h["val_f1_promedio"].max())


def correr(nombre, cfg, a, estado, epocas=15, paciencia=3, plateau=True, ultima=False):
    """Corre (o retoma) una corrida y devuelve su F1 promedio en val."""
    nombre = a.prefijo + nombre
    pedida = {**cfg, "epocas": a.epocas or epocas, "paciencia": paciencia, "escala": a.escala, "sin_plateau": not plateau}
    if (RESULTADOS / nombre / "f1_por_clase.csv").exists():
        guardada = json.loads((RESULTADOS / nombre / "config.json").read_text())
        distinta = {c: (guardada.get(c), v) for c, v in pedida.items() if guardada.get(c) != v}
        if distinta:   # cambió un paso anterior (p. ej. el lr elegido): hay que volver a correrla
            log(f"{nombre}: estaba con otra configuración {distinta}; se vuelve a correr")
            (RESULTADOS / nombre / "f1_por_clase.csv").unlink()
    if (RESULTADOS / nombre / "f1_por_clase.csv").exists():
        f1 = puntaje(nombre, ultima)
        log(f"{nombre}: ya estaba (F1 {f1:.4f})")
    else:
        esperar_gpu(a.esperar)
        cmd = [sys.executable, str(RNN), "--nombre", nombre, "--epocas", str(a.epocas or epocas),
               "--paciencia", str(paciencia), "--escala", str(a.escala),
               "--h", str(cfg["h"]), "--capas", str(cfg["capas"]), "--proyeccion", str(cfg["proyeccion"]),
               "--cabezas", cfg["cabezas"], "--dropout", str(cfg["dropout"]), "--k", str(cfg["k"]),
               "--alfa", str(cfg["alfa"]), "--lr", str(cfg["lr"]), "--weight-decay", str(cfg["weight_decay"]), "--notas", f"biRNN {nombre}"]
        if cfg["bidireccional"]:
            cmd.append("--bidireccional")
        if not plateau:
            cmd.append("--sin-plateau")
        (RESULTADOS / nombre).mkdir(parents=True, exist_ok=True)
        log(f"{nombre}: empieza · {json.dumps(cfg)}")
        t0 = time.time()
        with open(RESULTADOS / nombre / "log.txt", "w") as salida:
            subprocess.run(cmd, stdout=salida, stderr=subprocess.STDOUT, check=True, cwd=RAIZ)
        f1 = puntaje(nombre, ultima)
        log(f"{nombre}: F1 {f1:.4f} · {(time.time() - t0) / 60:.1f} min")
    estado["corridas"][nombre] = {"f1_promedio": f1, "config": cfg}
    ESTADO.write_text(json.dumps(estado, indent=2, ensure_ascii=False))
    return f1


def probar(nombre, cambio, mejor, a, estado):
    """Corre la mejor configuración con `cambio`; si mejora el F1, pasa a ser la mejor."""
    cfg = {**mejor["config"], **cambio}
    f1 = correr(nombre, cfg, a, estado)
    gana = f1 > mejor["f1"]
    if gana:
        mejor.update(f1=f1, config=cfg, corrida=a.prefijo + nombre)
    estado["pasos"].append({"corrida": a.prefijo + nombre, "cambio": cambio, "f1": f1, "queda": gana})
    estado["mejor"] = mejor
    ESTADO.write_text(json.dumps(estado, indent=2, ensure_ascii=False))
    log(f"  -> {'se queda' if gana else 'no mejora'} · mejor hasta acá: {mejor['corrida']} ({mejor['f1']:.4f})")
    return gana


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prueba", action="store_true", help="escala 2 %, 1 época, prefijo prueba_ y todas las corridas")
    ap.add_argument("--no-esperar", dest="esperar", action="store_false", help="no esperar a que se libere la GPU")
    a = ap.parse_args()
    a.prefijo, a.escala, a.epocas, a.todas = ("prueba_", 0.02, 1, True) if a.prueba else ("", 1.0, None, False)
    global ESTADO
    ESTADO = RESULTADOS / f"{a.prefijo}birnn_estado.json"
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    estado = json.loads(ESTADO.read_text()) if ESTADO.exists() else {}
    estado.update(corridas=estado.get("corridas", {}), pasos=[])
    t0 = time.time()

    # B0: learning rate, 3 épocas sin early stopping ni plateau; se elige por el F1 de la última época
    f1_lr = {lr: correr(f"B0_lr{lr:g}", {**BASE, "lr": lr}, a, estado, epocas=3, paciencia=0, plateau=False,
                        ultima=True) for lr in (3e-4, 1e-3, 3e-3, 1e-2)}
    lr = max(f1_lr, key=f1_lr.get)
    log(f"B0: lr elegido {lr:g} ({f1_lr})")

    # B1: base bidireccional
    cfg = {**BASE, "lr": lr}
    mejor = {"f1": correr("B1_base", cfg, a, estado), "config": cfg, "corrida": a.prefijo + "B1_base"}

    # B2: capas (3 solo si 2 mejora)
    if probar("B2a_capas2", {"capas": 2}, mejor, a, estado) or a.todas:
        probar("B2b_capas3", {"capas": 3}, mejor, a, estado)
    probar("B3_proy256", {"proyeccion": 256}, mejor, a, estado)
    probar("B4_mlp", {"cabezas": "mlp"}, mejor, a, estado)
    # capacidad antes que la regularización: h = 512 puede rendir más pero sobreajustar antes
    queda_h512 = probar("B5_h512", {"h": 512}, mejor, a, estado)
    probar("B6_drop02", {"dropout": 0.2}, mejor, a, estado)
    probar("B6b_wd1e-2", {"weight_decay": 1e-2}, mejor, a, estado)
    if not queda_h512 or a.todas:   # h = 512 perdió sin regularizar: se le da otra chance con dropout
        probar("B6c_h512_drop02", {"h": 512, "dropout": 0.2}, mejor, a, estado)

    estado["minutos"] = round((time.time() - t0) / 60, 1)
    ESTADO.write_text(json.dumps(estado, indent=2, ensure_ascii=False))
    log(f"listo en {estado['minutos']} min · mejor: {mejor['corrida']} (F1 {mejor['f1']:.4f}) · {mejor['config']}")


if __name__ == "__main__":
    main()
