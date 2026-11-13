# TP II — Resultados del modelo a.i: Random Forest con promedio de embeddings de mBERT

Plan: `docs/plan_RF_ai.md`. Código: `notebooks/modelo-a-i.ipynb` y `scripts/rf.py --modelo a.i` (las dos corridas:
`scripts/correr_rf.py --modelo a.i`). Datos: el dataset del RF (`scripts/armar_rf.py`, las mismas filas que a.ii).
Evaluación: F1 macro a nivel palabra con `scripts/metricas.py`, sobre el conjunto común de val (203.287 palabras).
Artefactos: `resultados/rf_ai/`.

## Resumen

| Corrida | Entrada | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| a.ii A0 — clase mayoritaria | — | 0,497 | 0,229 | 0,228 | 0,318 |
| a.ii A2 — atributos a mano | 11 | 0,629 | 0,305 | 0,396 | 0,444 |
| **a.i `embeddings` — base** | **768** | **0,638** | **0,358** | **0,612** | **0,536** |
| a.i `embeddings_hp` — con búsqueda de hiperparámetros | 768 | 0,643 | 0,359 | 0,629 | 0,544 |
| c — BiRNN `B9_capas3` | secuencia | 0,851 | 0,769 | 0,847 | 0,822 |

**Modelo de a.i (`embeddings`): F1 promedio 0,536 en validación** (ini 0,638 · fin 0,358 · cap 0,612). El script da
exactamente lo mismo que el notebook, que calculaba el F1 por su cuenta con sklearn. Entrenar los tres bosques
lleva ~5 minutos en CPU, contra ~30 segundos de a.ii.

**Con búsqueda de hiperparámetros (`embeddings_hp`): 0,544** (+0,008, casi todo en `cap`). El detalle está más abajo
y en `docs/barrido_RF.md`.

**Sin evaluación en test.** Ningún modelo del grupo se evaluó todavía en test. Esa pasada se hace una sola vez, al
final y para los cuatro modelos a la vez, cuando el grupo lo coordine.

## Comparación con a.ii, clase por clase

F1 de cada clase en val. a.i y a.ii sin búsqueda; la columna "a.i hp" es `embeddings_hp`.

| Clase | % en val | a.i | a.i hp | a.ii | a.i − a.ii |
| --- | --- | --- | --- | --- | --- |
| `¿` | 1,37 | 0,293 | 0,300 | 0,269 | +0,024 |
| `,` | 5,93 | 0,217 | 0,218 | 0,151 | +0,066 |
| `.` | 7,99 | 0,239 | 0,236 | 0,137 | +0,102 |
| `?` | 1,36 | 0,112 | 0,114 | 0,066 | +0,046 |
| `cap 0` | 83,72 | 0,834 | 0,840 | 0,694 | +0,140 |
| `cap 1` | 15,76 | 0,460 | 0,458 | 0,289 | +0,171 |
| `cap 2` | 0,13 | 0,561 | 0,618 | 0,225 | **+0,336** |
| `cap 3` | 0,40 | 0,591 | 0,602 | 0,377 | +0,215 |

- **a.i gana en todas las clases.** La diferencia más chica está en `¿` (+0,024): los interrogativos llevan tilde, y
  esa regla ortográfica alcanza para que once atributos lleguen casi al mismo lugar que 768 dimensiones.
- **La brecha más grande está en la capitalización rara** (`cap 2` +0,336, `cap 3` +0,215), al revés de la hipótesis
  previa de que a.ii ganaría en las clases "visibles en la forma". El embedding **identifica la palabra**: memoriza
  que `youtube`, `mcgraw` o `nasa` llevan mayúscula, mientras que a.ii solo ve "larga, pocas vocales, varios
  subtokens".
- **`fin` es malo en los dos** (0,358 y 0,305): lo que decide la puntuación final está en la palabra siguiente, que
  ningún modelo no secuencial ve. Es el hueco que cierra la BiRNN (0,769).

## Búsqueda de hiperparámetros

Protocolo común con a.ii (`scripts/barrido_rf.py`; detalle en `docs/barrido_RF.md`).

| Tarea | Ganador | F1 base | F1 ganador |
| --- | --- | --- | --- |
| `ini` | `max_depth=10`, `min_samples_leaf=10`, `sqrt` | 0,6379 | **0,6429** |
| `fin` | `max_depth=30`, `min_samples_leaf=20`, `log2` | 0,3581 | 0,3586 |
| `cap` | `max_depth=30`, `min_samples_leaf=20`, `log2` | 0,6115 | **0,6294** |

- **Los ganadores regularizan más que la base**: hojas de 10 o 20 palabras en vez de 1, y en `fin` y `cap`, 9
  columnas por corte (`log2`) en vez de 27. Con 768 columnas, la base sobreajustaba un poco. De paso, los bosques
  ganadores entrenan en menos de la mitad del tiempo.
- **La mejora de `cap` se concentra en las clases raras** (`cap 2` +0,058, `cap 3` +0,011). Con 264 palabras de
  `cap 2` en val, parte de esa suba es ruido de elegir con val.
- **En `ini` gana la misma configuración que en a.ii.**
- **`class_weight="balanced"` es lo peor del espacio**: `ini` cae a ~0,42 (contra ~0,64 sin pesos), porque train ya
  está balanceado y pesar más las clases raras hace que se predigan de más en val.
- **La brecha con a.ii no es un efecto del ajuste**: pasa de 0,092 sin barrer a 0,099 con los dos barridos.

## Curva de aprendizaje: a.i todavía aprovecha datos, sobre todo en `cap`

Configuración base, prefijos de train. Números en `resultados/rf_ai/embeddings/curva.csv` y figura en
`docs/figuras/rf_ai_embeddings_curva.png` (`rf.py --analisis`); dan idénticos a los del notebook.

| palabras de train | ini | fin | cap |
| --- | --- | --- | --- |
| 10.000 | 0,594 | 0,338 | 0,543 |
| 25.000 | 0,628 | 0,339 | 0,569 |
| 50.000 | 0,635 | 0,344 | 0,584 |
| 100.000 | 0,636 | 0,349 | 0,593 |
| 250.000 | 0,637 | 0,355 | 0,606 |
| 500.000 | 0,638 | 0,358 | 0,612 |

- **`ini` satura con ~50 mil palabras**: los que abren pregunta (`qué`, `cómo`, `dónde`, `por`) son pocos y
  frecuentes.
- **`cap` sigue creciendo** (+0,069 de 10 mil a 500 mil): el conjunto de nombres propios, siglas y marcas es abierto,
  y cada palabra nueva que el modelo ve con mayúscula es identidad que aprende.
- **`fin` sube despacio y queda bajo** (0,338 → 0,358): más datos no reemplazan el contexto que falta.

Contraste con a.ii: su curva es plana desde las 10 mil palabras (`cap` 0,364 → 0,396). **El embedding tiene más para
aprender; los atributos llegan a su techo enseguida.**

## Resultado por corpus (`embeddings`, val)

| Corpus | ini | fin | cap | promedio | palabras |
| --- | --- | --- | --- | --- | --- |
| Europarl | 0,550 | 0,332 | 0,739 | 0,541 | 20.222 |
| OpenSubtitles | 0,668 | 0,388 | 0,524 | 0,527 | 77.215 |
| TED | 0,577 | 0,340 | 0,631 | 0,516 | 7.703 |
| NewsCommentary | 0,528 | 0,325 | 0,639 | 0,497 | 10.744 |
| ln | 0,535 | 0,304 | 0,626 | 0,488 | 30.991 |
| GlobalVoices | 0,551 | 0,304 | 0,607 | 0,487 | 19.284 |
| all_wikis | 0,496 | 0,299 | 0,617 | 0,471 | 37.128 |

- **OpenSubtitles es el mejor en puntuación y el peor en capitalización**. Hipótesis, sin medir: los diálogos tienen
  muchas preguntas y oraciones cortas (más `¿` y `.` para aprender), y en los subtítulos casi toda mayúscula es "primera
  palabra de la oración", algo que la palabra aislada no puede ver.
- **Europarl es el mejor en `cap`** (0,739). Hipótesis, sin medir: nombres de instituciones y países que se repiten
  mucho, justo lo que el embedding memoriza.
- La variación entre corpus (0,471 a 0,541) es mayor que en a.ii (0,406 a 0,446): el embedding depende más del
  vocabulario de cada tipo de texto.

## Dónde se equivoca

Configuración base; completo en `resultados/rf_ai/embeddings/errores.txt` (igual al del notebook):

- **`¿` de más con `por` (1.864 falsos positivos), `te`, `qué`, `puede`, `puedo`, `tienes`, `verdad`.** El modelo
  aprendió que `por` abre preguntas (`¿por qué...?`) y que los verbos de segunda persona y los modales (`puede`,
  `puedo`, `tienes`, `podría`) suelen estar en una. Es una regla **léxica**, distinta de la de a.ii, que dispara `¿` con
  cualquier palabra con tilde (`así`, `sólo`, `día`).
- **`?` casi nunca se acierta**: `quieres`, `ese`, `todos`, `sí` cierran preguntas en val y se predicen como "nada" o
  como `,`. Son palabras cualquiera: lo que las hace final de pregunta es la oración, no la palabra.
- **`cap 2` falla en compuestos raros pegados** (`openworld`, `goalref`, `julianassange` → `cap 1`), pero acierta
  `youtube`, que a.ii perdía: el embedding conoce la palabra.

## Conclusiones para el póster

1. **El promedio de embeddings no aporta contexto, aporta identidad léxica.** También clasifica palabras aisladas, y
   aun así le gana a los atributos a mano en todas las clases, porque identificar la palabra vale más que describir
   su forma. La mayor ventaja está en la capitalización de palabras raras.
2. **Los atributos a mano compiten solo donde hay una regla ortográfica explícita** (la tilde de los
   interrogativos, en `¿`).
3. **Ningún modelo clásico resuelve la puntuación final** (a.i 0,358, a.ii 0,305), y eso justifica el salto a las
   arquitecturas secuenciales: es la tarea donde la BiRNN más gana (0,769).
4. **Más datos y mejor ajuste ayudan más a a.i que a a.ii**, y en los dos casos en `cap`: el embedding tiene más para
   aprender. Aun así, ni lo uno ni lo otro mueve mucho; el techo lo pone que el modelo no ve la oración.

## Pendientes

- Definir con el grupo qué par va al póster: sin ajustar (`embeddings` y A2) o ajustados (`embeddings_hp` y A2hp).
- CSV de predicciones para el test de la cátedra (`scripts/csv_catedra.py` ya da los tokens de cada palabra; falta
  conectarlo con el modelo) y la pasada de test, coordinada con el grupo.
