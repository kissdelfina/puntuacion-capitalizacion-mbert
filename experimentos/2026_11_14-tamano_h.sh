#!/usr/bin/env bash
# Tamaño de la representación interna (h, unidades por dirección de cada capa LSTM) sobre birnn_3capas_coma1.5_preg1.5
# (BiLSTM de 3 capas, dropout 0,2; pesos de clase: coma 1,5, `¿` y `?` 1,5; lambdas 1 1 1), que usa h 256.
# Nunca se movió h. La entrada son los embeddings de mBERT (768), así que con 256 la primera capa ya comprime. h 128
# dice cuánto se pierde con menos capacidad (si casi nada, el cuello de botella no es la LSTM); 384 y 512 si sobra.
# Mismo dropout (0,2) en todas, para que lo único que cambie sea h. Con 512 hay ~3,5 veces más parámetros en la LSTM:
# mirar en el historial si la pérdida de val sube antes (overfitting) que con 256.
# Todo lo demás igual (lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). La mejor época se
# elige con el F1 promedio en todo val.
#
#   bash experimentos/2026_11_14-tamano_h.sh            # las 3 corridas (~1 h 15 min en la 3090)
#   bash experimentos/2026_11_14-tamano_h.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (h 256 es birnn_3capas_coma1.5_preg1.5, ya entrenada):
#   birnn_3capas_coma1.5_preg1.5_h128   --h 128
#   birnn_3capas_coma1.5_preg1.5_h384   --h 384
#   birnn_3capas_coma1.5_preg1.5_h512   --h 512
#
# Qué mirar: F1 promedio y por tarea contra h, parámetros, minutos por época, y la época de la mejor (si con h grande
# llega antes y después cae, es overfitting).
# Resumen en resultados/rnn/tamano_h.csv, con birnn_3capas_coma1.5_preg1.5 (h 256) al lado.
source "$(dirname "$0")/comun.sh"

NOTAS="tamaño h sobre coma 1,5 + preguntas 1,5 (14/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_h128|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 128"
  "birnn_3capas_coma1.5_preg1.5_h384|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 384"
  "birnn_3capas_coma1.5_preg1.5_h512|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5)

correr_tanda "$@"
