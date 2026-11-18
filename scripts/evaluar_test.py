# Evalúa la BiRNN final en test, una sola vez. Se corre en venus (con GPU):
#   uv run python scripts/evaluar_test.py
# Escribe los reportes en resultados/test/, en todo test y en el conjunto común de test (*_comun).
import json

import numpy as np

from tp2 import metricas as M
from tp2 import rnn as R

NOMBRE = "birnn_3capas_coma1.5_preg1.5_h512_drop04"
SALIDA = R.RAIZ / "resultados" / "test"


def main():
    disp = "cuda" if R.torch.cuda.is_available() else "cpu"
    modelo, k = R.cargar(R.MODELOS / NOMBRE / "mejor.pt", disp)
    test = R.Split("test", disp)
    _, p, v = R.evaluar(modelo, test, k)
    pos, meta = R.indices_muestra_rf(test, "test")
    assert (v[pos] == meta[R.TAREAS].to_numpy()).all()
    corpus = np.repeat(test.corpus, np.diff(test.off_palabras))

    SALIDA.mkdir(parents=True, exist_ok=True)
    for sufijo, pp, vv, cc, split in (("", p, v, corpus, "test"),
                                      ("_comun", p[pos], v[pos], meta["corpus"], "test_comun")):
        f1 = M.f1_tareas(vv, pp)
        M.f1_por_clase(vv, pp).to_csv(SALIDA / f"f1_por_clase{sufijo}.csv", float_format="%.4f")
        M.por_grupo(vv, pp, cc).to_csv(SALIDA / f"por_corpus{sufijo}.csv", float_format="%.4f")
        (SALIDA / f"reporte{sufijo}.txt").write_text(M.reporte(vv, pp))
        conf = {t: m.round(4).tolist() for t, m in M.matrices_confusion(vv, pp).items()}
        (SALIDA / f"confusion{sufijo}.json").write_text(json.dumps(conf))
        M.registrar(f"RNN {NOMBRE}", f1, split=split, notebook="scripts/evaluar_test.py")
        print(f"{split} ({len(vv):,} palabras): " + ", ".join(f"{t} {f1[t]:.4f}" for t in f1))


if __name__ == "__main__":
    main()
