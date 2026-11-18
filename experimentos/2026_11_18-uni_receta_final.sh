#!/usr/bin/env bash
# Control para comparar uni contra bi: la receta de la BiRNN final (drop04) pero unidireccional.
# Misma config: 3 capas, h 512, dropout 0,4, coma y ? con peso 1,5, ¿ con peso 1,5, lr 1e-3, 15 épocas, semilla 2026.
# La segunda corrida suma shift k = 3: la salida de cada token sale después de leer 3 tokens más.
#
#   bash experimentos/2026_11_18-uni_receta_final.sh            # las 2 corridas
#   bash experimentos/2026_11_18-uni_receta_final.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Resumen en resultados/rnn/uni_receta_final.csv, con rnn_3capas y la BiRNN final al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="receta de la BiRNN final en la uni (18/11)"
RECETA="--capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4"
CORRIDAS=(
  "rnn_3capas_coma1.5_preg1.5_h512_drop04|$RECETA"
  "rnn_3capas_coma1.5_preg1.5_h512_drop04_k3|$RECETA --k 3"
)
COMPARAR=(rnn_3capas birnn_3capas_coma1.5_preg1.5_h512_drop04)

correr_tanda "$@"
