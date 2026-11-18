#!/usr/bin/env bash
# Extensión (sugerida por los profes para el final): ajustar la tabla de embeddings de mBERT en vez de dejarla
# congelada. Parte del mejor modelo hasta ahora, birnn_3capas_coma1.5_preg1.5_h512_drop04 (0,8248 en todo val), con
# la misma config y una sola diferencia: --lr-emb 1e-4. La tabla arranca en los embeddings de mBERT y se entrena con
# lr 1e-4 (10 veces menos que la red: son 92M de parámetros contra ~18M); mismo weight decay (1e-4).
# Solo cambian las filas de los tokens que aparecen en train (32.802 de 119.547; en val, el 0,025 % de los tokens
# no aparece en train y conserva el embedding original de mBERT).
# Todo lo demás igual (BiLSTM de 3 capas, h 512, dropout 0,4; pesos de clase: coma 1,5, `¿` y `?` 1,5; lambdas 1 1 1;
# lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). Mejor época por F1 promedio en todo val.
#
#   bash experimentos/2026_11_16-embeddings.sh            # las corridas (~50 min cada una en la 3090)
#   bash experimentos/2026_11_16-embeddings.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-4   --h 512 --dropout 0.4 --lr-emb 1e-4
#   birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-3   --h 512 --dropout 0.4 --lr-emb 1e-3   (agregada el 16/11)
# Con 1e-4 dio 0,8237 en todo val contra 0,8248 de drop04 (dentro del ruido). La de 1e-3 prueba el otro extremo: la
# tabla con el mismo lr que la red. Como el script saltea las corridas terminadas, volver a correrlo hace solo esta.
#
# Disco: la tabla entrenada va en cada checkpoint (~370 MB más por .pt), así que con --sin-epocas se guardan solo
# ultimo.pt y mejor.pt (~0,8 GB). La mejor época ya se elige con todo val.
# Qué mirar: si el F1 sube respecto de drop04 más allá del ruido entre semillas (~0,002) y si el overfitting
# aparece antes (pérdida de val mínima más temprano).
# Resumen en resultados/rnn/embeddings.csv, con drop04 (tabla congelada) al lado.
source "$(dirname "$0")/comun.sh"

COMUNES+=(--sin-epocas)   # solo mejor.pt y ultimo.pt
NOTAS="embeddings entrenables sobre drop04 (16/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-4|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4 --lr-emb 1e-4"
  "birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-3|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4 --lr-emb 1e-3"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5_h512_drop04)

correr_tanda "$@"
