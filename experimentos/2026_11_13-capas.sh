#!/usr/bin/env bash
# Tanda de la noche del 13/11: qué agregan una segunda y una tercera capa a la RNN y a la BiRNN, y cuánto varía el
# resultado con otra semilla. Todo igual a las corridas básicas (LSTM, h 256, lr 1e-3, batch 256, 15 épocas, sin early
# stopping ni plateau) salvo lo que dice cada corrida.
#
#   bash experimentos/2026_11_13-capas.sh            # las 6 corridas (~2-4 h en la 3090)
#   bash experimentos/2026_11_13-capas.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (en orden de importancia):
#   birnn_2capas      BiLSTM de 2 capas (dropout 0,2 entre capas)    vs birnn_basica (1 capa)
#   rnn_2capas        LSTM de 2 capas (dropout 0,2 entre capas)      vs rnn_basica (1 capa)
#   birnn_3capas      BiLSTM de 3 capas (dropout 0,2 entre capas)    ¿sigue mejorando?
#   rnn_3capas        LSTM de 3 capas (dropout 0,2 entre capas)
#   birnn_2capas_s2   birnn_2capas con otra semilla (2027)           ruido entre semillas: ¿las diferencias son reales?
#   rnn_2capas_s2     rnn_2capas con otra semilla (2027)
#
# Resumen en resultados/rnn/capas.csv (incluye las básicas si están).
source "$(dirname "$0")/comun.sh"

NOTAS="tanda capas (13/11)"
CORRIDAS=(
  "birnn_2capas|--bidireccional --capas 2 --dropout 0.2"
  "rnn_2capas|--capas 2 --dropout 0.2"
  "birnn_3capas|--bidireccional --capas 3 --dropout 0.2"
  "rnn_3capas|--capas 3 --dropout 0.2"
  "birnn_2capas_s2|--bidireccional --capas 2 --dropout 0.2 --semilla 2027"
  "rnn_2capas_s2|--capas 2 --dropout 0.2 --semilla 2027"
)
COMPARAR=(rnn_basica birnn_basica)

correr_tanda "$@"
