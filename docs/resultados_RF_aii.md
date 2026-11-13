# TP II — Resultados del modelo a.ii: Random Forest con atributos a mano

Plan: `docs/plan_RF_aii.md`. Código: `scripts/atributos.py` y `notebooks/modelo-a-ii.ipynb`. Datos: el dataset del RF
(`scripts/armar_rf.py`, las mismas filas que a.i). Evaluación: F1 macro a nivel palabra con `scripts/metricas.py`,
sobre el conjunto común de val (203.287 palabras). Artefactos de cada corrida: `resultados/rf_aii/`.

## Resumen

| Corrida | Atributos | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| A0 — clase mayoritaria | — | 0,497 | 0,229 | 0,228 | 0,318 |
| A1 — solo forma de la palabra | 10 | 0,623 | 0,290 | 0,361 | 0,425 |
| **A2 — + `n_tokens`** | **11** | **0,629** | **0,305** | **0,396** | **0,443** |
| a.i — promedio de embeddings | 768 | 0,638 | 0,358 | 0,612 | 0,536 |
| c — BiRNN `B9_capas3` | secuencia | 0,851 | 0,769 | 0,847 | 0,822 |

**Modelo final de a.ii (`A2_forma_tokens`): F1 promedio 0,443 en validación** (ini 0,629 · fin 0,305 · cap 0,396).
Treinta segundos de entrenamiento, contra cinco minutos de a.i.

**Sin evaluación en test.** Ningún modelo del grupo se evaluó todavía en test: las 36 filas de
`resultados/modelos.csv` son de validación. Esa pasada se hace una sola vez, al final y para los cuatro modelos a la
vez, cuando el grupo lo coordine.

`n_tokens` aporta **+0,019** al promedio (0,425 → 0,443), casi todo en capitalización (0,361 → 0,396). Ese es
exactamente el costo de sacarlo si el grupo decide que no corresponde usarlo.

## Comparación con a.i, clase por clase

| Clase | % en val | a.ii | a.i | diferencia |
| --- | --- | --- | --- | --- |
| `¿` | 1,37 | 0,269 | 0,293 | **−0,024** |
| `,` | 5,93 | 0,151 | 0,217 | −0,066 |
| `.` | 7,99 | 0,137 | 0,239 | −0,102 |
| `?` | 1,36 | 0,066 | 0,112 | −0,046 |
| `cap 0` | 83,72 | 0,694 | 0,834 | −0,140 |
| `cap 1` | 15,76 | 0,289 | 0,460 | −0,171 |
| `cap 2` | 0,13 | 0,223 | 0,561 | −0,337 |
| `cap 3` | 0,40 | 0,377 | 0,591 | −0,214 |

- **En `¿` los dos modelos empatan.** Once números de superficie llegan casi al mismo lugar que 768 dimensiones de
  mBERT, porque hay una regla ortográfica explícita que capturar: los interrogativos del español llevan tilde.
- **La capitalización es donde se abre la brecha, también en `cap 2` y `cap 3`.** La hipótesis previa era que a.ii
  ganaría ahí por ser clases "morfológicas"; **la medición la desmiente**. El promedio de embeddings identifica la
  palabra y no solo su forma, así que a.i memoriza que `youtube` o `nasa` llevan mayúscula.
- **`fin` es malo en los dos**, porque depende de lo que viene después de la palabra. Es el hueco que cierra la
  BiRNN, que salta a 0,769 en esa tarea.

## Importancia de los atributos (por permutación, sobre val)

Caída del F1 macro al desordenar cada columna:

| Atributo | ini | fin | cap |
| --- | --- | --- | --- |
| `pos_tilde` | **0,107** | 0,004 | −0,002 |
| `prop_vocales` | 0,073 | 0,022 | 0,101 |
| `largo` | 0,068 | **0,039** | 0,161 |
| `n_acentos` | 0,056 | 0,001 | 0,002 |
| `n_tokens` | 0,038 | 0,029 | **0,178** |
| `prop_letras_distintas` | 0,032 | 0,020 | 0,024 |
| `racha_consonantes` | 0,031 | 0,017 | 0,134 |
| `doble_consonante_extranjera` | 0,000 | 0,000 | 0,005 |
| `termina_en_mente` | 0,000 | 0,000 | 0,002 |
| `termina_en_cion` | 0,000 | −0,000 | 0,001 |
| `termina_en_ez` | 0,000 | −0,000 | 0,005 |

- `pos_tilde` es **el atributo más importante para `¿`**, por encima de todo lo demás.
- Para `cap` mandan `n_tokens`, `largo` y `racha_consonantes`: las tres son medidas de "qué tan rara es la palabra".
- Para `fin` no hay nada: el mejor es `largo` con 0,039.
- **Cuatro de los once atributos no aportan nada medible** (las tres terminaciones y la doble consonante): se
  encienden en menos del 1,3 % de las palabras, así que aunque sean precisas no mueven un F1 macro.

## Curva de aprendizaje: el techo es la representación, no los datos

| palabras de train | ini | fin | cap |
| --- | --- | --- | --- |
| 10.000 | 0,611 | 0,302 | 0,364 |
| 50.000 | 0,626 | 0,302 | 0,382 |
| 100.000 | 0,629 | 0,301 | 0,392 |
| 500.000 | 0,629 | 0,305 | 0,396 |

**Multiplicar los datos por cincuenta mueve el promedio menos de dos puntos.** Con once atributos, el modelo
aprendió con 10.000 palabras todo lo que esos once atributos pueden decir.

## Resultado por corpus (A2, val)

| Corpus | ini | fin | cap | promedio | palabras |
| --- | --- | --- | --- | --- | --- |
| Europarl | 0,610 | 0,310 | 0,419 | 0,446 | 20.222 |
| OpenSubtitles | 0,641 | 0,306 | 0,345 | 0,431 | 77.215 |
| GlobalVoices | 0,566 | 0,290 | 0,435 | 0,430 | 19.284 |
| NewsCommentary | 0,536 | 0,309 | 0,438 | 0,428 | 10.744 |
| ln | 0,563 | 0,286 | 0,412 | 0,420 | 30.991 |
| TED | 0,585 | 0,307 | 0,366 | 0,419 | 7.703 |
| all_wikis | 0,499 | 0,282 | 0,436 | 0,406 | 37.128 |

El modelo es estable entre corpus (0,406 a 0,446). La única variación grande está en `ini`: OpenSubtitles 0,641
contra all_wikis 0,499, que es simplemente dónde hay preguntas y dónde no.

## Dónde se equivoca

Las palabras donde más predice `¿` de más son `qué`, `así`, `sólo`, `día`, `estás`, `podría`: **todas con tilde**.
El modelo aprendió "tiene tilde → probablemente abre pregunta", regla que acierta en `qué`, `cómo`, `quién`,
`dónde` y `cuándo` y se dispara con cualquier palabra acentuada. Es a la vez su mejor señal y su error más
frecuente, y no tiene cómo separarlas sin mirar el contexto.

En `cap 2` falla justo donde el atributo no alcanza: `youtube` (un solo subtoken) y `openworld` o `goalref` (dos) se
predicen como minúscula, porque "pocos subtokens" es la señal de palabra común.

## Conclusiones para el póster

1. **Los atributos a mano compiten solo donde hay una regla ortográfica explícita.** La tilde de los interrogativos
   alcanza para empatar con los embeddings en `¿`; para todo lo demás, no.
2. **El promedio de embeddings no aporta contexto, aporta identidad léxica.** También clasifica palabras aisladas, y
   aun así gana, porque identificar la palabra vale más que describir su forma.
3. **Ningún modelo clásico resuelve la puntuación final** (0,305 y 0,358), y eso justifica el salto a las
   arquitecturas secuenciales: es la tarea donde la BiRNN más gana.
4. **Más datos no arreglan una representación pobre**: la curva de aprendizaje es plana desde las 10.000 palabras.

## Pendientes

- **Búsqueda de hiperparámetros**: una compañera la está haciendo. Cuando termine se define si la corrió solo
  para a.i o también para a.ii; si a.ii queda afuera, la hacemos nosotros. Hasta entonces a.ii usa la configuración
  de a.i, que es lo que mantiene pareja la comparación.
- `n_tokens`: **confirmado por el grupo el 2026-11-13**, el modelo a reportar es A2 (promedio 0,443).
- Falta el lector del CSV de test de la cátedra y el escritor del CSV de predicciones, que son compartidos con a.i y
  con las RNN.
