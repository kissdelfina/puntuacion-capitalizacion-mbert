#!/usr/bin/env bash
# Pesos intermedios para la coma, entre 1 y 2, sobre birnn_3capas (BiLSTM de 3 capas, dropout 0,2). En
# experimentos/2026_11_14-peso_coma.sh el peso 2 subió el F1 de la coma (0,606 -> 0,624) a costa del punto, y 3 y 4
# empeoraron todo: acá se busca dónde está el mejor equilibrio entre 1 y 2. Todo lo demás igual a birnn_3capas
# (h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026).
#
#   bash experimentos/2026_11_14-peso_coma_fino.sh            # las 3 corridas (~1 h en la 3090)
#   bash experimentos/2026_11_14-peso_coma_fino.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma1.25   --pesos-fin 1 1.25 1 1
#   birnn_3capas_coma1.5    --pesos-fin 1 1.5 1 1
#   birnn_3capas_coma1.75   --pesos-fin 1 1.75 1 1
#
# Qué mirar: precisión y recall de la coma y el F1 del punto (reporte_completo.txt), junto con las de peso 1 a 4.
# Resumen en resultados/rnn/peso_coma_fino.csv, con birnn_3capas y las de peso 2, 3 y 4 al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="peso de la coma, intermedios (14/11)"
CORRIDAS=(
  "birnn_3capas_coma1.25|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.25 1 1"
  "birnn_3capas_coma1.5|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1"
  "birnn_3capas_coma1.75|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.75 1 1"
)
COMPARAR=(birnn_3capas birnn_3capas_coma2 birnn_3capas_coma3 birnn_3capas_coma4)

correr_tanda "$@"
