#!/usr/bin/env bash
# Más peso a la coma en la pérdida del signo final, sobre el mejor modelo hasta ahora (birnn_3capas: BiLSTM de 3 capas,
# dropout 0,2, F1 0,818 en todo val). La coma es la clase más floja (F1 0,61, recall 0,55): pierde casi la mitad. Pesos
# a mano (--pesos-fin NADA COMA PUNTO PREG): cada coma cuenta 2, 3 o 4 veces más que cualquier otra palabra. Todo lo
# demás igual a birnn_3capas (h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026).
#
#   bash experimentos/2026_11_14-peso_coma.sh            # las 3 corridas (~1 h en la 3090)
#   bash experimentos/2026_11_14-peso_coma.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma2   --pesos-fin 1 2 1 1
#   birnn_3capas_coma3   --pesos-fin 1 3 1 1
#   birnn_3capas_coma4   --pesos-fin 1 4 1 1
#
# Qué mirar: precisión y recall de la coma (reporte_completo.txt), no solo el F1, y que el punto no empeore.
# Resumen en resultados/rnn/peso_coma.csv, con birnn_3capas al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="peso de la coma (14/11)"
CORRIDAS=(
  "birnn_3capas_coma2|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 2 1 1"
  "birnn_3capas_coma3|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 3 1 1"
  "birnn_3capas_coma4|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 4 1 1"
)
COMPARAR=(birnn_3capas)

correr_tanda "$@"
