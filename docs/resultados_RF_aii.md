# TP II — Resultados del modelo a.ii: Random Forest con atributos a mano

Plan: `docs/plan_RF_aii.md`. Código: `scripts/rf.py --modelo a.ii` (todas las corridas: `scripts/correr_rf.py
--modelo a.ii`), `src/tp2/atributos.py` y `src/tp2/barrido_rf.py`. Datos: el dataset del RF
(`scripts/armar_rf.py`, las mismas filas que a.i). Evaluación: F1 macro a nivel palabra con `src/tp2/metricas.py`,
sobre el conjunto común de val (203.287 palabras). Artefactos de cada corrida: `resultados/rf_aii/`.

## Resumen

| Corrida | Atributos | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| A0 — clase mayoritaria | — | 0,497 | 0,229 | 0,228 | 0,318 |
| A1 — solo forma de la palabra | 10 | 0,623 | 0,290 | 0,360 | 0,424 |
| A1hp — A1 con búsqueda de hiperparámetros | 10 | 0,623 | 0,291 | 0,361 | 0,425 |
| **A2 — + `n_tokens`** | **11** | **0,629** | **0,305** | **0,396** | **0,444** |
| A2hp — A2 con búsqueda de hiperparámetros | 11 | 0,633 | 0,305 | 0,396 | 0,445 |
| a.i — promedio de embeddings | 768 | 0,638 | 0,358 | 0,612 | 0,536 |
| a.i ajustado (`embeddings_hp`) | 768 | 0,643 | 0,359 | 0,629 | 0,544 |
| c — BiRNN `B9_capas3` | secuencia | 0,851 | 0,769 | 0,847 | 0,822 |

**Modelo final de a.ii (`A2_forma_tokens`): F1 promedio 0,444 en validación** (ini 0,629 · fin 0,305 · cap 0,396).
Treinta segundos de entrenamiento, contra cinco minutos de a.i. Con búsqueda de hiperparámetros (`A2hp_forma_tokens`)
sube a 0,445, solo por `ini` (ver la sección de la búsqueda).

Los números son los de `scripts/rf.py`. El notebook original, corrido en otra máquina con el mismo código y la misma
semilla, daba lo mismo salvo en el cuarto decimal (A2 0,4433 contra 0,4435; A1 0,4246 contra 0,4243), y los
análisis de abajo (importancias, curva, errores) se reprodujeron igual.

**Sin evaluación en test.** Ningún modelo del grupo se evaluó todavía en test: todas las filas de
`resultados/modelos.csv` son de validación. Esa pasada se hace una sola vez, al final y para los cuatro modelos a la
vez, cuando el grupo lo coordine.

`n_tokens` aporta **+0,019** al promedio (0,424 → 0,444), casi todo en capitalización (0,361 → 0,396). Ese es
exactamente el costo de sacarlo si el grupo decide que no corresponde usarlo.

## Búsqueda de hiperparámetros: no cambia casi nada

Protocolo común con a.i (`src/tp2/barrido_rf.py`, detalle y resultados de los dos modelos en `docs/barrido_RF.md`): 21
candidatos en 100 mil palabras, los 3 mejores de cada tarea más la base reentrenados con las 500 mil, gana el mejor
F1 en val.

| Tarea | Ganador en A2hp | F1 base | F1 ganador |
| --- | --- | --- | --- |
| `ini` | `max_depth=10`, `min_samples_leaf=10`, `sqrt` | 0,6288 | **0,6333** |
| `fin` | la base | 0,3053 | 0,3053 |
| `cap` | la base | 0,3964 | 0,3964 |

- **El promedio sube +0,0015** (0,4435 → 0,4450), todo en `ini`, que prefiere árboles más chicos y regularizados.
  En `fin` y `cap` la base gana la final. En A1 pasa lo mismo: +0,0008.
- **La etapa 2 hizo falta**: en `cap`, el mejor candidato con 100 mil palabras (`max_features=1`,
  `min_samples_leaf=20`, 0,423) cae a 0,381 con las 500 mil, por debajo de la base. Sin la final con todo train, la
  búsqueda habría empeorado el modelo.
- **`class_weight="balanced"` es lo peor del espacio**: los diez candidatos que lo usan quedan últimos en `ini`
  (~0,38 contra ~0,63) y en `cap` (~0,29 contra ~0,39), y entre los últimos en `fin`. Train ya está balanceado por la clase más rara y val tiene la distribución
  natural: pesar todavía más las clases raras hace que se predigan de más.
- a.i, con la misma búsqueda, sube +0,008 (0,536 → 0,544, casi todo en `cap`): la brecha entre los dos modelos
  pasa de 0,092 a 0,099, así que **no es un efecto del ajuste**.
- Es la misma conclusión que la curva de aprendizaje, por otro lado: **el techo es la representación**. Ni más
  datos ni otra configuración del bosque sacan más de once atributos.

Las secciones siguientes son del modelo A2; las de A2hp (`resultados/rf_aii/A2hp_forma_tokens/`) son iguales en
`fin` y `cap`, y en `ini` cambian en el tercer decimal.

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

- Definir con el grupo qué par va al póster: los dos clásicos sin ajustar (A2 y a.i `embeddings`) o los dos
  ajustados (A2hp y a.i `embeddings_hp`). Ver `docs/barrido_RF.md`.
- `n_tokens`: **confirmado por el grupo el 2026-11-13**, el modelo a reportar es A2 (promedio 0,444).
- Falta el lector del CSV de test de la cátedra y el escritor del CSV de predicciones, que son compartidos con a.i y
  con las RNN.
