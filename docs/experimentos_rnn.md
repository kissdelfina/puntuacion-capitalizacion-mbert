# Experimentos con RNN y BiRNN — resumen por tanda

Todas las tandas en orden cronológico (13 al 15/11). Cada tanda tiene su script en `experimentos/` y su resumen en
`resultados/rnn/<tanda>.csv`; el detalle por época de cada corrida está en `resultados/rnn/<corrida>/historial.csv`.

**Cómo leer las tablas**

- Números: F1 macro a nivel palabra en **todo val** (~10,2 M de palabras), en la **mejor época elegida con ese mismo
  F1 promedio**. El promedio es la media de las tres tareas (ini, fin, cap).
- Configuración común salvo lo que diga cada tabla: LSTM, h 256 por dirección, lr 1e-3, batch 256, 15 épocas, sin
  early stopping ni plateau, semilla 2026, embeddings de mBERT congelados. El entrenamiento en sí está explicado en
  [`entrenamiento_rnn.md`](entrenamiento_rnn.md).
- **Negrita**: lo que se eligió en cada tanda y pasó a ser la base de la siguiente.
- Ruido de semilla: ~0,0015–0,002 en la BiRNN (ver tanda 1). Diferencias más chicas que eso no alcanzan solas para
  decidir; cuentan si son parte de una tendencia.
- \* En las corridas anteriores al 14/11 el F1 por clase sale del `mejor.pt`, que se elegía con el conjunto común y
  puede ser de otra época que la de la fila. `scripts/reelegir_epoca.py` lo corregía, pero no se llegó a correr y se
  sacó en la limpieza del 16/11 (queda en el historial de git, commit 87e5887). Las columnas de F1 por tarea de
  todas las tablas sí son de la mejor época por todo val, porque salen de `historial.csv`.

---

## Tanda 1 — RNN vs. BiRNN, capas y dropout (13–14/11)

Scripts: `2026_11_13-capas.sh`, `2026_11_13-capas_regla_cap.sh` (reentrena todo con la regla de capitalización
nueva: último token en la RNN, promedio de los tokens en la BiRNN) y `2026_11_14-basicas_dropout.sh`.

| Modelo | Capas | Dropout | Mejor época | ini | fin | cap | **Promedio** |
|---|---|---|---|---|---|---|---|
| RNN | 1 | 0 | 14 | 0,7276 | 0,5231 | 0,8104 | 0,6870 |
| RNN | 1 | 0,2 | 13 | 0,7229 | 0,5076 | 0,8067 | 0,6790 |
| RNN | 2 | 0 | 15 | 0,7293 | 0,5366 | 0,8094 | 0,6918 |
| RNN | 2 | 0,2 | 15 | 0,7272 | 0,5258 | 0,8172 | 0,6901 |
| RNN | 3 | 0 | 9 | 0,7319 | 0,5372 | 0,8142 | **0,6944** |
| RNN | 3 | 0,2 | 15 | 0,7299 | 0,5336 | 0,8195 | 0,6943 |
| BiRNN | 1 | 0 | 14 | 0,8335 | 0,7059 | 0,8367 | 0,7920 |
| BiRNN | 1 | 0,2 | 15 | 0,8326 | 0,7036 | 0,8340 | 0,7900 |
| BiRNN | 2 | 0 | 6 | 0,8428 | 0,7416 | 0,8488 | 0,8111 |
| BiRNN | 2 | 0,2 | 11 | 0,8444 | 0,7461 | 0,8508 | 0,8138 |
| BiRNN | 3 | 0 | 6 | 0,8469 | 0,7497 | 0,8498 | 0,8155 |
| **BiRNN** | **3** | **0,2** | 15 | 0,8488 | 0,7542 | 0,8531 | **0,8187** |

- La BiRNN le gana a la RNN por ~0,12, casi todo en fin (0,75 vs. 0,53): para saber si una palabra lleva coma o
  punto hace falta ver lo que viene después.
- Más capas ayudan, con rendimientos decrecientes (BiRNN: +0,022 de 1 a 2 capas, +0,005 de 2 a 3).
- El dropout solo sirve con varias capas. Sin dropout, la BiRNN de 2 y 3 capas tiene su mejor época en la 6 y
  después overfittea.
- La RNN de 3 capas con dropout 0 y con 0,2 dan lo mismo; nos quedamos con `rnn_3capas` (0,2).
- **Ruido de semilla:** `birnn_2capas` con semilla 2027 dio fin 0,7442 vs. 0,7461 e ini 0,8448 vs. 0,8444. (Esa
  corrida es de antes de la regla de cap nueva: su cap no es comparable.)

## Tanda 2 — Peso de la coma, barrido grueso (14/11)

Script: `2026_11_14-peso_coma.sh`. Base: BiRNN 3 capas, dropout 0,2. Cambia `--pesos-fin 1 X 1 1` (cada coma pesa X
veces más en la pérdida de fin). Motivo: la coma era la clase más floja (F1 0,61, recall 0,55).

| Peso coma | Mejor época | fin | cap | **Promedio** | F1 `,` | F1 `.` |
|---|---|---|---|---|---|---|
| 1 (base) | 15 | 0,7542 | 0,8531 | 0,8187 | 0,606\* | 0,787\* |
| 2 | 12 | 0,7547 | 0,8533 | 0,8186 | 0,624 | 0,780 |
| 3 | 10 | 0,7480 | 0,8529 | 0,8164 | 0,606 | 0,765 |
| 4 | 14 | 0,7427 | 0,8498 | 0,8133 | 0,603 | 0,760 |

- Con peso 2 la coma mejora a costa del punto; con 3 y 4 empeora todo (demasiadas comas falsas).

## Tanda 3 — Peso de la coma, barrido fino (14/11)

Script: `2026_11_14-peso_coma_fino.sh`.

| Peso coma | Mejor época | fin | cap | **Promedio** | F1 `,` | F1 `.` |
|---|---|---|---|---|---|---|
| 1,25 | 11 | 0,7563 | 0,8548 | 0,8198 | 0,616 | 0,786 |
| **1,5** | 12 | 0,7561 | 0,8544 | **0,8194** | 0,624 | 0,784 |
| 1,75 | 10 | 0,7565 | 0,8535 | 0,8197 | 0,625 | 0,781 |

- Entre 1,25 y 1,75 el promedio es el mismo. Se eligió 1,5 porque la coma queda con precisión y recall parejos
  (0,615 / 0,632).
- Los pesos de clase funcionan como un umbral: mueven el balance precisión/recall dentro de la tarea.

## Tanda 4 — Peso de `¿` y `?` (14/11)

Script: `2026_11_14-peso_pregunta.sh`. Base: coma 1,5. Cambia `--pesos-ini 1 X` y el peso del `?` en `--pesos-fin`
(los dos juntos, porque van de a pares).

| Peso preguntas | Mejor época | ini | fin | **Promedio** | F1 `¿` | F1 `?` |
|---|---|---|---|---|---|---|
| 1 (coma 1,5) | 12 | 0,8476 | 0,7561 | 0,8194 | 0,699 | 0,646 |
| 1,25 | 10 | 0,8504 | 0,7574 | 0,8207 | 0,705 | 0,650 |
| **1,5** | 9 | 0,8507 | 0,7580 | **0,8207** | 0,705 | 0,651 |
| 1,75 | 10 | 0,8505 | 0,7571 | 0,8201 | 0,705 | 0,650 |
| 2 | 8 | 0,8499 | 0,7561 | 0,8192 | 0,704 | 0,652 |
| 3 | 8 | 0,8460 | 0,7516 | 0,8163 | 0,696 | 0,639 |
| 4 | 8 | 0,8368 | 0,7440 | 0,8104 | 0,678 | 0,618 |

- Ganancia chica con 1,25–1,5; desde 3 empeora.

## Tanda 5 — Lambda de fin (14/11)

Script: `2026_11_14-lambda_fin.sh`. Base: coma 1,5 + preguntas 1,5. Cambia `--lambdas 1 X 1`: cuánto pesa la pérdida
de fin frente a la de ini y cap.

| λ fin | Mejor época | ini | fin | cap | **Promedio** |
|---|---|---|---|---|---|
| **1** | 9 | 0,8507 | 0,7580 | 0,8534 | **0,8207** |
| 1,25 | 10 | 0,8506 | 0,7579 | 0,8526 | 0,8204 |
| 1,5 | 10 | 0,8501 | 0,7580 | 0,8509 | 0,8197 |
| 2 | 9 | 0,8500 | 0,7595 | 0,8497 | 0,8197 |

- fin sube apenas y cap baja más: la LSTM compartida reparte su capacidad entre tareas. Se queda λ 1.
- El barrido fino (1,05, 1,10, 1,15) quedó armado pero no se corrió; el script se sacó en la limpieza del 16/11.

## Tanda 6 — Tamaño de la representación h (14/11)

Script: `2026_11_14-tamano_h.sh`. Base: coma 1,5 + preguntas 1,5, dropout 0,2. Cambia `--h`.

| h | Parámetros | Mejor época | ini | fin | cap | **Promedio** | min/época |
|---|---|---|---|---|---|---|---|
| 128 | 1,7 M | 15 | 0,8483 | 0,7507 | 0,8483 | 0,8158 | 0,7 |
| 256 | 5,3 M | 9 | 0,8507 | 0,7580 | 0,8534 | 0,8207 | 1,2 |
| 384 | 10,6 M | 8 | 0,8518 | 0,7596 | 0,8534 | 0,8216 | 2,0 |
| **512** | 17,9 M | 7 | 0,8518 | 0,7619 | 0,8553 | **0,8230** | 2,9 |

- Más capacidad ayuda, pero overfittea antes: la pérdida de val llega a su mínimo en la época 14 con h 128 y en la 5
  con h 512 (F1 de train 0,937 en la época 15).

## Tanda 7 — Dropout para h 512 (15/11)

Scripts: `2026_11_15-h512_dropout.sh` (0,3 y 0,4) y `2026_11_15-h512_dropout_alto.sh` (0,5 y 0,6).

| Dropout | Mejor época | ini | fin | cap | **Promedio** | F1 `,` | F1 `?` | F1 train ép. 15 |
|---|---|---|---|---|---|---|---|---|
| 0,2 | 7 | 0,8518 | 0,7619 | 0,8553 | 0,8230 | 0,628 | 0,656 | 0,937 |
| 0,3 | 7 | 0,8532 | 0,7633 | 0,8559 | 0,8241 | 0,630 | 0,660 | 0,922 |
| **0,4** | 7 | 0,8537 | 0,7641 | 0,8567 | **0,8248** | 0,630 | 0,662 | 0,909 |
| 0,5 | 8 | 0,8531 | 0,7625 | 0,8551 | 0,8236 | 0,628 | 0,660 | 0,898 |
| 0,6 | 8 | 0,8530 | 0,7608 | 0,8561 | 0,8233 | 0,625 | 0,658 | 0,888 |

- U invertida con el máximo en 0,4 (también la menor pérdida de val: 0,3204). Más dropout suaviza el overfitting
  pero no corre el pico, y desde 0,5 empieza a perder fin.

---

## Camino al mejor modelo (BiRNN)

| Paso | Corrida | Promedio todo val | Δ |
|---|---|---|---|
| Inicio | `birnn_basica` (1 capa) | 0,7920 | — |
| + 3 capas y dropout 0,2 | `birnn_3capas` | 0,8187 | +0,0267 |
| + peso coma 1,5 | `birnn_3capas_coma1.5` | 0,8194 | +0,0007 |
| + peso preguntas 1,5 | `birnn_3capas_coma1.5_preg1.5` | 0,8207 | +0,0013 |
| + h 512 | `..._h512` | 0,8230 | +0,0023 |
| + dropout 0,4 | **`birnn_3capas_coma1.5_preg1.5_h512_drop04`** | **0,8248** | +0,0018 |

## Relación con la serie B (`docs/resultados_biRNN.md`)

La serie B0–B9 (cadenas `experimentos/correr_birnn.py` y `correr_birnn_reg.py`) exploró la BiRNN con **otra
optimización**: lr 1e-2, weight decay 1e-2–3e-2, plateau y early stopping. Su mejor modelo, `B9_capas3` (3 × 256,
dropout 0,2, wd 3e-2, lr 1e-2), dio **0,822 en el conjunto común**. Las tandas de este documento usan lr 1e-3 y
weight decay 1e-4, y el mejor da **0,8174 en el conjunto común** (0,8248 en todo val). No son del todo comparables:

- B9 no tiene F1 en todo val (es anterior a esa columna) y el conjunto común (~203 mil palabras) es ruidoso.
- B9 usa la regla de capitalización vieja (primer token).

Habría que evaluar B9 en todo val y probar el weight decay de la serie B sobre la configuración de acá.

Pendiente: entrenar los embeddings partiendo del mejor modelo (sugerencia de la cátedra).
