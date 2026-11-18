#!/usr/bin/env bash
# Peso de los signos de pregunta (`¿` en la cabeza ini y `?` en la fin, los dos juntos porque van de a pares) sobre
# birnn_3capas_coma1.5 (BiLSTM de 3 capas, dropout 0,2, coma con peso 1,5). En esa base el `?` tiene precisión 0,74 y
# recall 0,58, y un 25 % de las preguntas termina con punto; el `¿`, 0,82 y 0,61. Acá se busca si subirles el peso
# mejora el recall sin romper el punto, como pasó con la coma. Todo lo demás igual a birnn_3capas (h 256, lr 1e-3,
# batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026).
#
# Es la primera tanda con el criterio nuevo de rnn.py: la mejor época se elige con el F1 en todo val (no el común).
#
#   bash experimentos/2026_11_14-peso_pregunta.sh            # las 6 corridas (~2 h en la 3090)
#   bash experimentos/2026_11_14-peso_pregunta.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (todas con --pesos-fin 1 1.5 1 X y --pesos-ini 1 X):
#   birnn_3capas_coma1.5_preg1.25 · _preg1.5 · _preg1.75 · _preg2 · _preg3 · _preg4
#
# Qué mirar: precisión y recall de `¿` y `?`, el F1 del punto y el de la coma (columnas por clase del resumen y
# reporte_completo.txt), contra birnn_3capas_coma1.5 (peso 1 en las preguntas).
# Resumen en resultados/rnn/peso_pregunta.csv, con birnn_3capas y birnn_3capas_coma1.5 al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="peso de ¿ y ? sobre coma 1,5 (14/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.25|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.25 --pesos-ini 1 1.25"
  "birnn_3capas_coma1.5_preg1.5|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5"
  "birnn_3capas_coma1.5_preg1.75|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.75 --pesos-ini 1 1.75"
  "birnn_3capas_coma1.5_preg2|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 2 --pesos-ini 1 2"
  "birnn_3capas_coma1.5_preg3|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 3 --pesos-ini 1 3"
  "birnn_3capas_coma1.5_preg4|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 4 --pesos-ini 1 4"
)
COMPARAR=(birnn_3capas birnn_3capas_coma1.5)

correr_tanda "$@"
