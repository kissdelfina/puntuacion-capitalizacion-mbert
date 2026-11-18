#!/usr/bin/env bash
# Sigue a 2026_11_15-h512_dropout.sh: con h 512, más dropout mejoró de forma monótona (todo val, mejor época):
# 0,2 → 0,8230, 0,3 → 0,8241, 0,4 → 0,8248, con las tres tareas subiendo y el overfitting más suave (pérdida de val
# mínima en la época 5 con 0,2 y en la 7 con 0,4). Como 0,4 quedó en el borde de lo probado, acá se busca el máximo
# con 0,5 y 0,6. El dropout de nn.LSTM va entre capas; rnn.py lo aplica también antes de las cabezas.
# Todo lo demás igual (BiLSTM de 3 capas, h 512; pesos de clase: coma 1,5, `¿` y `?` 1,5; lambdas 1 1 1; lr 1e-3,
# batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). La mejor época se elige con el F1 promedio en
# todo val.
#
#   bash experimentos/2026_11_15-h512_dropout_alto.sh            # las 2 corridas (~1 h 30 min en la 3090)
#   bash experimentos/2026_11_15-h512_dropout_alto.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma1.5_preg1.5_h512_drop05   --h 512 --dropout 0.5
#   birnn_3capas_coma1.5_preg1.5_h512_drop06   --h 512 --dropout 0.6
#
# Qué mirar: si el F1 sigue subiendo o ya baja (subajuste: F1 de train cerca del de val y el pico corriéndose a
# épocas tardías; con 15 épocas puede quedar corto).
# Resumen en resultados/rnn/h512_dropout_alto.csv, con h 256 y h 512 con dropout 0,2, 0,3 y 0,4 al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="dropout alto para h 512 sobre coma 1,5 + preguntas 1,5 (15/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_h512_drop05|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.5"
  "birnn_3capas_coma1.5_preg1.5_h512_drop06|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.6"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5 birnn_3capas_coma1.5_preg1.5_h512 birnn_3capas_coma1.5_preg1.5_h512_drop03
          birnn_3capas_coma1.5_preg1.5_h512_drop04)

correr_tanda "$@"
