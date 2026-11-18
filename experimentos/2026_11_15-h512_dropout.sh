#!/usr/bin/env bash
# Más dropout para h 512 sobre birnn_3capas_coma1.5_preg1.5 (BiLSTM de 3 capas; pesos de clase: coma 1,5, `¿` y `?`
# 1,5; lambdas 1 1 1). En 2026_11_14-tamano_h.sh, h 512 fue la mejor (0,8230 en todo val contra 0,8207 de h 256),
# pero con dropout 0,2 overfittea temprano: la pérdida de val toca su mínimo en la época 5, el pico de F1 está en
# las épocas 5–8 y en la 15 termina en 0,8162 (F1 de train 0,937). Si el dropout frena eso, el pico debería llegar
# más tarde y más alto.
# Todo lo demás igual (lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). La mejor época se
# elige con el F1 promedio en todo val.
#
#   bash experimentos/2026_11_15-h512_dropout.sh            # las 2 corridas (~1 h 30 min en la 3090)
#   bash experimentos/2026_11_15-h512_dropout.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (dropout 0,2 es birnn_3capas_coma1.5_preg1.5_h512, ya entrenada):
#   birnn_3capas_coma1.5_preg1.5_h512_drop03   --h 512 --dropout 0.3
#   birnn_3capas_coma1.5_preg1.5_h512_drop04   --h 512 --dropout 0.4
#
# Qué mirar: F1 promedio y su época, y en el historial si la pérdida de val tarda más en subir (val_perdida contra
# trainm_f1_promedio).
# Resumen en resultados/rnn/h512_dropout.csv, con h 256 y h 512 con dropout 0,2 al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="dropout para h 512 sobre coma 1,5 + preguntas 1,5 (15/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_h512_drop03|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.3"
  "birnn_3capas_coma1.5_preg1.5_h512_drop04|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5 birnn_3capas_coma1.5_preg1.5_h512)

correr_tanda "$@"
