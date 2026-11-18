#!/usr/bin/env bash
# Importancia de la tarea de puntuación final (lambda de fin) frente a ini y cap, sobre birnn_3capas_coma1.5_preg1.5
# (BiLSTM de 3 capas, dropout 0,2; pesos de clase: coma 1,5, `¿` y `?` 1,5). Los pesos de clase movieron el balance
# precisión/recall dentro de fin; acá se cambia cuánto pesa fin en la pérdida total (--lambdas INI FIN CAP), que es lo
# que más le cuesta al modelo (F1 0,758 contra 0,85 de ini y cap). Con Adam, escalar la pérdida de una tarea casi no
# cambia los pasos de su propia cabeza: el efecto va sobre todo a la LSTM compartida, que pasa a priorizar fin.
# Todo lo demás igual a birnn_3capas (h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau,
# semilla 2026). La mejor época se elige con el F1 promedio en todo val (sin ponderar por lambda).
#
#   bash experimentos/2026_11_14-lambda_fin.sh            # las 3 corridas (~1 h en la 3090)
#   bash experimentos/2026_11_14-lambda_fin.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (lambda 1 es birnn_3capas_coma1.5_preg1.5, ya entrenada):
#   birnn_3capas_coma1.5_preg1.5_lfin1.25   --lambdas 1 1.25 1
#   birnn_3capas_coma1.5_preg1.5_lfin1.5    --lambdas 1 1.5 1
#   birnn_3capas_coma1.5_preg1.5_lfin2      --lambdas 1 2 1
#
# Qué mirar: si fin sube sin que bajen ini y cap (el promedio), y las clases de fin (resumen y reporte_completo.txt).
# Resumen en resultados/rnn/lambda_fin.csv, con birnn_3capas y birnn_3capas_coma1.5_preg1.5 al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="lambda de fin sobre coma 1,5 + preguntas 1,5 (14/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_lfin1.25|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --lambdas 1 1.25 1"
  "birnn_3capas_coma1.5_preg1.5_lfin1.5|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --lambdas 1 1.5 1"
  "birnn_3capas_coma1.5_preg1.5_lfin2|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --lambdas 1 2 1"
)
COMPARAR=(birnn_3capas birnn_3capas_coma1.5_preg1.5)

correr_tanda "$@"
