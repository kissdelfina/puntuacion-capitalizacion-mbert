#!/usr/bin/env bash
# Sigue a 2026_11_16-embeddings.sh. Entrenar la tabla de mBERT junto con la red empeoró de forma monótona (todo val:
# congelada 0,8248, lr-emb 1e-4 0,8237, lr-emb 1e-3 0,8216, con la mejor época bajando de la 7 a la 4). Idea a probar:
# que la red aprenda más rápido que la tabla (red con lr 1e-2, tabla con 1e-3), para que la tabla se ajuste a una red
# que ya sabe algo en vez de perseguir una red que todavía es ruido.
# Como lr 1e-2 para la red también es un cambio (nuestra línea usa 1e-3; la serie B de JuanCruz usó 1e-2 con weight
# decay 1e-2/3e-2 y B9 dio 0,822 en el conjunto común), va también el control con la tabla congelada. Así se separa el
# efecto del lr de la red del de entrenar la tabla.
# Todo lo demás igual a drop04 (BiLSTM de 3 capas, h 512, dropout 0,4; pesos de clase: coma 1,5, `¿` y `?` 1,5;
# lambdas 1 1 1; weight decay 1e-4, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). Mejor época
# por F1 promedio en todo val. Se guardan solo ultimo.pt y mejor.pt (--sin-epocas).
#
#   bash experimentos/2026_11_16-lr_red.sh            # las 2 corridas (~50 min cada una en la 3090)
#   bash experimentos/2026_11_16-lr_red.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma1.5_preg1.5_h512_drop04_lr1e-2           --lr 1e-2                (control: tabla congelada)
#   birnn_3capas_coma1.5_preg1.5_h512_drop04_lr1e-2_emb1e-3   --lr 1e-2 --lr-emb 1e-3
#
# Qué mirar: primero el control contra drop04 (¿lr 1e-2 sirve con h 512 y weight decay 1e-4, o se vuelve inestable?);
# después la tabla entrenada contra el control. Si la pérdida de train salta o el F1 se cae en las primeras épocas,
# es el lr de la red, no la tabla.
# Resumen en resultados/rnn/lr_red.csv, con drop04 y las de embeddings al lado.
source "$(dirname "$0")/comun.sh"

COMUNES+=(--sin-epocas)   # solo mejor.pt y ultimo.pt
NOTAS="red con lr 1e-2 sobre drop04, con y sin tabla entrenada (16/11)"
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_h512_drop04_lr1e-2|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4 --lr 1e-2"
  "birnn_3capas_coma1.5_preg1.5_h512_drop04_lr1e-2_emb1e-3|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4 --lr 1e-2 --lr-emb 1e-3"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5_h512_drop04 birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-4
          birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-3)

correr_tanda "$@"
