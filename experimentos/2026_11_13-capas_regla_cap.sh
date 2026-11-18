#!/usr/bin/env bash
# Reentrena las RNN y BiRNN de 1, 2 y 3 capas con la regla nueva de capitalización (scripts/rnn.py, `regla_cap`: del
# último token en la unidireccional, del promedio de los tokens en la bidireccional; antes salía del primero). Hace
# falta reentrenar porque la regla cambia el F1 de cada época y con él qué época queda como mejor.pt. Mismos nombres y
# misma configuración que antes (LSTM, h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla
# 2026): pisa los resultados viejos, que quedan en el historial de git. El historial nuevo trae también
# el F1 de cap con las tres reglas (primer token, último y promedio: *_cap_{primero,ultimo,promedio}), y se guardan los pesos de cada época (data/modelos/*/epoca_NN.pt).
#
#   bash experimentos/2026_11_13-capas_regla_cap.sh            # las 10 corridas (~2 h en la 3090)
#   bash experimentos/2026_11_13-capas_regla_cap.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas, en orden:
#   sin dropout      rnn_basica, birnn_basica, rnn_2capas_d0, birnn_2capas_d0, rnn_3capas_d0, birnn_3capas_d0
#   dropout 0,2      rnn_2capas, birnn_2capas, rnn_3capas, birnn_3capas
#
# Resumen en resultados/rnn/capas_regla_cap.csv.
source "$(dirname "$0")/comun.sh"

NOTAS="regla cap nueva (13/11)"
CORRIDAS=(
  "rnn_basica|--dropout 0"
  "birnn_basica|--bidireccional --dropout 0"
  "rnn_2capas_d0|--capas 2 --dropout 0"
  "birnn_2capas_d0|--bidireccional --capas 2 --dropout 0"
  "rnn_3capas_d0|--capas 3 --dropout 0"
  "birnn_3capas_d0|--bidireccional --capas 3 --dropout 0"
  "rnn_2capas|--capas 2 --dropout 0.2"
  "birnn_2capas|--bidireccional --capas 2 --dropout 0.2"
  "rnn_3capas|--capas 3 --dropout 0.2"
  "birnn_3capas|--bidireccional --capas 3 --dropout 0.2"
)
COMPARAR=()

correr_tanda "$@"
