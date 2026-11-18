"""Segunda cadena de la RNN bidireccional (docs/plan_biRNN.md, B8–B9): más regularización y 3 capas regularizadas,
partiendo de B6b. Misma lógica que experimentos/correr_birnn.py (retoma, espera la GPU, cada cambio se queda solo si mejora).

    nohup uv run python experimentos/correr_birnn_reg.py > resultados/rnn/birnn_reg_log.txt 2>&1 &

Estado: resultados/rnn/birnn_reg_estado.json.
"""
import argparse
import json
import time

import correr_birnn as cb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prueba", action="store_true", help="escala 2 %%, 1 época, prefijo prueba_ y todas las corridas")
    ap.add_argument("--no-esperar", dest="esperar", action="store_false")
    a = ap.parse_args()
    a.prefijo, a.escala, a.epocas, a.todas = ("prueba_", 0.02, 1, True) if a.prueba else ("", 1.0, None, False)
    cb.ESTADO = cb.RESULTADOS / f"{a.prefijo}birnn_reg_estado.json"
    estado = json.loads(cb.ESTADO.read_text()) if cb.ESTADO.exists() else {}
    estado.update(corridas=estado.get("corridas", {}), pasos=[])
    t0 = time.time()

    # punto de partida: B6b (mejor de la primera cadena)
    cfg = {**cb.BASE, "lr": 0.01, "capas": 2, "dropout": 0.2, "weight_decay": 1e-2}
    mejor = {"f1": cb.correr("B6b_wd1e-2", cfg, a, estado), "config": cfg, "corrida": a.prefijo + "B6b_wd1e-2"}

    # B8: regularización más fuerte (wd 1e-1 solo si 3e-2 mejora)
    if cb.probar("B8a_wd3e-2", {"weight_decay": 3e-2}, mejor, a, estado) or a.todas:
        cb.probar("B8b_wd1e-1", {"weight_decay": 1e-1}, mejor, a, estado)
    cb.probar("B8c_drop03", {"dropout": 0.3}, mejor, a, estado)
    # B9: 3 capas con la mejor regularización (B2b perdió sin dropout, que también va entre capas)
    cb.probar("B9_capas3", {"capas": 3}, mejor, a, estado)

    estado["minutos"] = round((time.time() - t0) / 60, 1)
    cb.ESTADO.write_text(json.dumps(estado, indent=2, ensure_ascii=False))
    cb.log(f"listo en {estado['minutos']} min · mejor: {mejor['corrida']} (F1 {mejor['f1']:.4f}) · {mejor['config']}")


if __name__ == "__main__":
    main()
