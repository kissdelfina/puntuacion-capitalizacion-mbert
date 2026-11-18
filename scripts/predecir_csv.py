# Completa el CSV de la cátedra con las predicciones de la BiRNN elegida.
#   uv run python scripts/predecir_csv.py data/datos_test.csv resultados/predicciones_test.csv
# Por palabra se toma lo mismo que en rnn.evaluar: ¿ del primer token, signo final del último y cap según regla_cap.
import argparse

import numpy as np
import torch

from tp2 import csv_catedra as C
from tp2 import rnn as R

MODELO = R.RAIZ / "data" / "modelos" / "birnn_3capas_coma1.5_preg1.5_h512_drop04" / "mejor.pt"


# probabilidades por token, en el orden de las filas del CSV
@torch.no_grad()
def probabilidades(modelo, k, ids, inicios, disp, tam=256):
    fines = np.r_[inicios[1:], len(ids)]
    ids = torch.tensor(ids)
    prob = {t: np.zeros((len(ids), n), np.float32) for t, n in R.N_CLASES.items()}
    orden = np.argsort(fines - inicios)
    for lote in np.array_split(orden, max(1, len(orden) // tam)):
        largos = fines[lote] - inicios[lote]
        x = torch.zeros(len(lote), largos.max() + k, dtype=torch.int64)
        for j, (a, n) in enumerate(zip(inicios[lote], largos)):
            x[j, :n] = ids[a:a + n]
        z = R.recortar(modelo(x.to(disp), torch.from_numpy(largos + k)), k, largos.max())
        for t, pt in prob.items():
            p = torch.softmax(z[t].float(), -1).cpu().numpy()
            for j, (a, n) in enumerate(zip(inicios[lote], largos)):
                pt[a:a + n] = p[j, :n]
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada")
    ap.add_argument("salida")
    ap.add_argument("--modelo", default=MODELO)
    a = ap.parse_args()

    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, k = R.cargar(a.modelo, disp)
    tokens = C.leer(a.entrada)
    inst = tokens["instancia_id"].to_numpy()
    inicios = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
    prob = probabilidades(modelo, k, tokens["token_id"].to_numpy(), inicios, disp)

    pal = C.palabras(tokens)
    primero, ultimo = pal["primero"].to_numpy(), pal["ultimo"].to_numpy()
    if R.regla_cap(modelo.bidireccional) == "promedio":
        cap = np.add.reduceat(prob["cap"], primero).argmax(1)
    else:
        cap = prob["cap"][ultimo].argmax(1)
    pred = np.stack([prob["ini"][primero].argmax(1), prob["fin"][ultimo].argmax(1), cap], 1)
    C.escribir(tokens, pred, a.salida)
    print(f"{len(pal):,} palabras de {len(inicios):,} instancias -> {a.salida}")


if __name__ == "__main__":
    main()
