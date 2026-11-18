#!/usr/bin/env bash
# RNN y BiRNN de 1 capa con dropout 0,2, para completar la grilla de experimentos/2026_11_13-capas_regla_cap.sh (ahí
# las de 1 capa son sin dropout). Con una sola capa el dropout no va entre capas: se aplica a la salida de la LSTM,
# antes de las cabezas. Todo lo demás igual (LSTM, h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni
# plateau, semilla 2026, regla de cap nueva).
#
#   bash experimentos/2026_11_14-basicas_dropout.sh            # las 2 corridas (~15 min en la 3090)
#   bash experimentos/2026_11_14-basicas_dropout.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   rnn_basica_drop02     LSTM de 1 capa, dropout 0,2     vs rnn_basica
#   birnn_basica_drop02   BiLSTM de 1 capa, dropout 0,2   vs birnn_basica
#
# Resumen en resultados/rnn/basicas_dropout.csv, con las básicas al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="básicas con dropout (14/11)"
CORRIDAS=(
  "rnn_basica_drop02|--dropout 0.2"
  "birnn_basica_drop02|--bidireccional --dropout 0.2"
)
COMPARAR=(rnn_basica birnn_basica)

correr_tanda "$@"
