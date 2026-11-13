# TP II — Plan del modelo a.ii: Random Forest con atributos a mano

Punto a.ii de la consigna: **algoritmo clásico, no secuencial, sin usar embeddings**, con atributos "a la antigua"
(`#vocales`, `#acentos`, ...). Es el espejo de a.i (`notebooks/modelo-a-i.ipynb`), que usa el promedio de los
embeddings de mBERT sobre **las mismas filas**, así que la comparación aísla una sola cosa: *qué tan lejos llega la
forma de la palabra frente a su embedding*.

Borrador de trabajo: todavía no se implementó nada. Las decisiones abiertas están al final.

## 1. Qué se compara y contra qué

| Modelo | Entrada | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| a.i (hecho) | promedio de embeddings mBERT (768) | 0,638 | 0,358 | 0,612 | 0,536 |
| **a.ii (este plan)** | **12–15 atributos a mano** | ? | ? | ? | ? |
| c BiRNN `B9_capas3` (hecho) | secuencia de embeddings | 0,851 | 0,769 | 0,847 | 0,822 |

Las tres se miden igual: F1 macro a nivel palabra (2 / 4 / 4 clases) sobre el **conjunto común de val** (las ~203 mil
palabras de `data/processed/rf/val_palabras.parquet`), con `scripts/metricas.py`. El test no se mira hasta el final.

Nota: a.i calculó el F1 con `f1_score(average="macro")` propio y no registró en `resultados/modelos.csv`. Sobre val
completo da el mismo número que `metricas.f1_tareas`, pero a.ii va a usar `metricas.py` y `metricas.registrar`, que es
lo que pide `CLAUDE.md`. Conviene después agregar también las filas de a.i a la tabla, para el póster.

## 2. Datos

- **Filas**: `data/processed/rf/{split}_palabras.parquet`, que genera `scripts/armar_rf.py`. Train: 500 mil palabras
  balanceadas por su clase más rara. Val y test: 1 de cada 50, distribución natural (~203 mil cada uno).
- **Etiquetas**: `{split}_y.npy` (`ini`, `fin`, `cap`), mismas filas y mismo orden.
- **Lo único que a.ii lee de cada fila**: la columna `palabra` (y `n_tokens`, ver decisión abierta 2). **No** usa
  `{split}_X_emb.npy`.
- La palabra viene de `instancias/{split}.parquet` → columna `entrada`: **minúscula y sin puntuación externa**, pero
  conserva apóstrofos, guiones y la coma interna de los números (`mcdonald's`, `estado-nación`, `40,000`).

### 2.1. Generar el dataset en esta máquina

`data/processed/rf/` no está generado acá, y `armar_rf.py` exige `mbert_word_embeddings.npy`, que implica bajar los
~700 MB de pesos de mBERT para calcular embeddings que a.ii **no usa**. Dos caminos:

1. **Agregar `--sin-embeddings` a `armar_rf.py`** (salta `promedios()` y no escribe `{split}_X_emb.npy`). El muestreo
   no toca los embeddings —`rng` se consume solo en `elegir()`— así que las filas salen **idénticas** a las de a.i.
   Es un cambio de pocas líneas en un script compartido del grupo; conviene avisarlo.
2. Bajar los pesos y correr `armar_rf.py` tal cual (~700 MB de descarga + 1,5 GB de `X_emb` en disco + ~2 min).

Recomendado: el 1, y de paso sirve a cualquiera del grupo que quiera rearmar las filas sin los embeddings.

## 3. Restricciones (lo que ningún atributo puede hacer)

- **No mirar mayúsculas ni puntuación de la palabra**: son las etiquetas. La entrada es la palabra normalizada.
- **No mirar vecinos.** Decidido: a.ii trabaja con la palabra aislada, igual que a.i sin `--vecinos`.
- **No usar metadatos que en el test no existan**: `corpus`, `grupo`, `id` de ventana.
- Las estadísticas que se calculen sobre el corpus salen **solo del split de train**.

Consecuencia que hay que asumir y escribir en el póster: **hay un techo estructural**.
`cap 1` está dominado por "primera palabra de la oración" y `fin = .` / `?` dependen sobre todo de lo que viene
*después* de la palabra. Sin vecinos, ningún atributo ve eso. Donde a.ii puede competir —y quizá ganar— es en
`cap 2`, `cap 3` e `ini` (`¿`), que son propiedades de la palabra misma.

## 4. Los atributos (decididos el 2026-11-12)

**14 atributos**, todos interpretables y defendibles de memoria en la devolución. Se calculan solo con la palabra:
nada de vecinos, de posición ni de metadatos del corpus.

### Bloque A — forma de la palabra (10)

| # | Atributo | Tipo | Definición | Para qué sirve |
| --- | --- | --- | --- | --- |
| 1 | `largo` | entero | cantidad de caracteres | **medido**: `cap 3` promedia 3,33 letras y `cap 2` 9,46, contra 4,7-5,6 del resto |
| 2 | `prop_vocales` | float 0–1 | vocales / caracteres | siglas (`pbi`, `fmi`) contra palabras españolas: 0,40 en `cap 3` contra 0,47 en `cap 0` |
| 3 | `n_acentos` | entero | cuenta de `á é í ó ú ü` | marca palabra española y, sobre todo, los **interrogativos** (`qué`, `cómo`, `dónde`) → `ini` |
| 4 | `racha_consonantes` | entero | racha consonántica más larga | siglas y extranjerismos |
| 5 | `prop_digitos` | float 0–1 | dígitos / caracteres | números → `cap 0`; frecuentes antes de coma (fechas, enumeraciones) |
| 6 | `tiene_apostrofo` | booleano | contiene `'` | `o'neill`, `mcdonald's` → `cap 2` |
| 7 | `tiene_guion` | booleano | contiene `-` | `coca-cola`, `al-qaeda`, `estado-nación` → `cap 2` |
| 8 | `termina_en_mente` | booleano | termina en `mente` | adverbios: casi nunca llevan mayúscula, suelen ir con coma |
| 9 | `termina_en_cion` | booleano | termina en `ción` o `ciones` | sustantivos abstractos (se toma el morfema, no solo el singular) |
| 10 | `termina_en_ez` | booleano | termina en `ez` | apellidos (`pérez`, `lópez`) → `cap 1`, y sustantivos (`vejez`) |

Las tres terminaciones son las que pidió el usuario explícitamente, **y ninguna más**: nada de sufijos de 3 letras
de alta cardinalidad. Son banderas sí/no, legibles en el gráfico de importancias y fáciles de defender.

### Bloque B — rareza (2)

| # | Atributo | Tipo | Definición | Para qué sirve |
| --- | --- | --- | --- | --- |
| 11 | `n_tokens` | entero | en cuántos subtokens de mBERT se parte la palabra (viene en el parquet) | **el atributo más discriminante que medimos**: `cap 2` promedia 3,88 subtokens contra 1,46-1,95 del resto. ⚠️ **en duda**, ver decisión abierta 1 |
| 12 | `log_freq` | float | `log(1 + veces que la palabra aparece en el train)` | separa palabra común de nombre propio o sigla; `0` = nunca vista |

### Bloque C — listas cerradas (2)

| # | Atributo | Tipo | Definición | Para qué sirve |
| --- | --- | --- | --- | --- |
| 13 | `clase_funcional` | categórica (5 valores) | interrogativo / artículo-preposición-conjunción / pronombre / auxiliar (`ser`, `estar`, `haber`) / otra | el grupo "interrogativo" es la señal más directa para `¿` |
| 14 | `tiene_letra_rara` | booleano | contiene `k`, `w`, `ç`, o los dígrafos `sh`, `ck`, `th` | extranjerismos y nombres propios → `cap 1/2/3` |

Las listas son fijas y cortas (~150 palabras), escritas a mano en `scripts/atributos.py`. `clase_funcional` es la
única categórica y tiene 5 valores, así que entra como entero sin problema.

### Descartado: el diccionario del train (bloque D)

**Decisión del 2026-11-12: no se usa.** Era la idea de darle al modelo, para cada palabra, con qué frecuencia
apareció capitalizada / con coma / con punto / con `¿` en el corpus de entrenamiento (lo que la consigna sugiere
para `cap 2`). Se descartó porque se parece más a memorizar un diccionario que a describir la palabra con
atributos, que es lo que pide el punto a.ii.

Hay que asumir las consecuencias y escribirlas en el póster, porque están medidas:

- **`cap 0` y `cap 1` son indistinguibles por la forma**: 0,47 contra 0,46 de proporción de vocales, 5,63 contra
  4,66 letras, 1,46 contra 1,52 subtokens. `cap 1` es sobre todo "primera palabra de la oración", que la palabra
  aislada no puede ver.
- **`fin` tampoco se ve en la forma**: las cuatro clases están entre 4,50 y 6,15 letras de promedio. Las palabras
  que cierran pregunta en los datos son `tal`, `vas`, `pasa`, `bien`, `eso`, `jueves`: palabras cualquiera.
- **Donde a.ii sí puede competir, e incluso ganarle a a.i, es en `cap 2` y `cap 3`**, que son propiedades visibles
  de la palabra (largo, subtokens, apóstrofo, guion, proporción de vocales).

Lo honesto, entonces, es que **a.ii va a quedar por debajo de a.i en el promedio** y la discusión del póster es
*por qué*: el promedio de embeddings es una representación léxica rica que distingue `madrid` de `mañana`, y
14 números de superficie no.

### Lo que también queda afuera

- **Posición en la ventana** (`palabra_idx`, `palabra_idx / n_palabras`). `armar_instancias.py` corta el **92 % de
  los bordes en fin de oración**, así que "última palabra de la ventana" equivale casi siempre a "fin de oración":
  inflaría el F1 de val y no sabemos si el test de la cátedra viene cortado igual. Solo como ablación documentada.
- **`corpus`**: metadato que en el test no vamos a tener.
- **Sufijos y prefijos de alta cardinalidad**: descartados a favor de las tres banderas.

## 5. Modelo

Tres `RandomForestClassifier` independientes, uno por tarea (`ini`, `fin`, `cap`), igual que a.i: mismo diseño, así
la comparación mide los atributos y nada más. Predicción = `argmax`, sin corregir priors (convención de
`metricas.py`).

Punto de partida, el de a.i: `n_estimators=100`, `max_depth=20`, `min_samples_split=5`, `random_state=2026`,
`n_jobs=-1`. Con 14 atributos en vez de 768 el entrenamiento pasa de ~100 s por tarea a segundos, así que hay
margen para barrer:

| Hiperparámetro | Valores | Por qué |
| --- | --- | --- |
| `n_estimators` | 100 → 300 | con pocos atributos es barato |
| `max_depth` | 20, 30, `None` | 14 atributos numéricos necesitan profundidad para combinarse |
| `min_samples_leaf` | 1, 5, 20 | control de sobreajuste |
| `max_features` | `sqrt` (≈4), 0,5, `None` | con 14 atributos, `sqrt` puede ser demasiado poco |
| `class_weight` | `None`, `balanced_subsample` | el train ya viene balanceado, así que `None` es la base |

## 6. Corridas planificadas

Cadena incremental al estilo de `docs/plan_biRNN.md`: cada corrida parte de la mejor y el cambio se queda si sube
el F1 promedio. Todo en CPU local, estimado muy por debajo de una hora en total.

| # | Corrida | Atributos | Qué responde |
| --- | --- | --- | --- |
| A0 | Línea base trivial (clase mayoritaria por tarea) | — | el piso: cuánto da no hacer nada |
| A1 | Bloque A | 10 | ¿cuánto se saca de la pura forma de la palabra? |
| A2 | A + B | 12 | ¿cuánto agregan `n_tokens` y `log_freq`? |
| A3 | A + B + C | 14 | **← a.ii completo** |
| A4 | Barrido de hiperparámetros sobre A3 | 14 | ¿cuánto queda por ajuste y cuánto por atributos? |
| A5 | Ablación: el mejor **sin `n_tokens`** | 13 | el costo de sacarlo, por si el grupo lo rechaza (decisión abierta 1) |
| A6 | Ablación: el mejor + posición en la ventana | 16 | medir el artefacto de los bordes y documentarlo |
| A7 | Curva de aprendizaje (10k → 500k) e importancias | — | espejo de la sección 7 de a.i; permutation importance |
| A8 | **Test, una sola vez**, con el modelo elegido | — | número final del póster |

Cada corrida registra una fila con `metricas.registrar` en `resultados/modelos.csv` (`RF a.ii A3`, etc.) y guarda
reporte, F1 por clase, confusión y F1 por corpus en `resultados/rf_aii/<corrida>/`, imitando lo que hace
`scripts/rnn.py` con `resultados/rnn/`.

## 7. Evaluación y análisis

Todo con `scripts/metricas.py`: `f1_tareas`, `f1_por_clase`, `reporte`, `matrices_confusion`, `por_grupo` (por
corpus) y `registrar`. Para el póster, además:

- **Comparación por clase contra a.i**: dónde gana cada uno. Hipótesis medible: a.ii gana en `cap 2` y `cap 3` y
  pierde en `cap 1` y en `fin`.
- **Importancia de atributos** por permutación sobre val (no la impureza de sklearn, que infla las de alta
  cardinalidad): el gráfico que explica qué atributo sirve para qué tarea.
- **Análisis de errores cualitativo**, cruzando con `val_palabras.parquet`, al estilo de la sección 5 de a.i.
- **Preguntas del póster**: "¿qué clase le costó más a qué modelo?" se contesta con la tabla de F1 por clase de los
  cuatro modelos; y a.i y a.ii son **tres modelos separados** por construcción, así que son el término de
  comparación del multitarea de la RNN.

## 8. Archivos

| Archivo | Qué es |
| --- | --- |
| `scripts/atributos.py` | **única fuente de los atributos**: una función por bloque, `atributos(palabras, n_tokens)` → DataFrame, las listas cerradas, y `python scripts/atributos.py` corre sus pruebas (al estilo de `etiquetas.py` y `metricas.py`) |
| `notebooks/modelo-a-ii.ipynb` | corridas A0–A8, evaluación, confusiones, importancias y análisis de errores |
| `docs/plan_RF_aii.md` | este plan |
| `docs/resultados_RF_aii.md` | tabla de corridas y conclusiones, al estilo de `resultados_biRNN.md` |
| `resultados/rf_aii/<corrida>/` | reporte, F1 por clase, confusión, F1 por corpus |

`atributos.py` aparte del notebook no es burocracia: el CSV de predicciones del test de la cátedra se genera con
las mismas funciones.

## 9. Lo que falta para el entregable final

Para predecir sobre el CSV de la cátedra, a.ii necesita **reconstruir la palabra a partir de los tokens** (pegar
los `##`) para poder calcular los atributos. Eso choca con la pregunta abierta del grupo (`docs/notas.md`): hay
palabras donde un token que no es el primero no empieza con `##` (`mcdonald's` → `m ##c ##dona ##ld ' s`, `40,000`,
`estado-nación`). El lector del CSV de test es **compartido** con a.i, la RNN y la BiRNN, y conviene escribirlo una
sola vez (está en los pendientes de `CLAUDE.md`). a.ii aporta el requisito extra de necesitar el *texto* de la
palabra, no solo sus índices.

## 10. Decisiones abiertas

1. **`n_tokens` queda en duda.** Se usa (es el mejor atributo para `cap 2`), pero el usuario lo tiene que consultar
   con sus compañeros: sale del tokenizador, no de la tabla de embeddings, pero es discutible frente a un
   "sin utilizar embeddings". Por eso está la ablación A5, que mide cuánto cuesta sacarlo.
2. **`log_freq` también sale de una tabla armada con el train**, aunque a diferencia del bloque D descartado **no
   mira las etiquetas**: es solo "qué tan común es esta palabra". Si se considera que cae del mismo lado que el
   diccionario, se saca y quedan 13 atributos.
3. **¿Agregamos las filas de a.i a `resultados/modelos.csv`?** Hoy la tabla del póster solo tiene RNN y BiRNN.

## 11. Anexo: defecto de datos encontrado el 2026-11-12

El **0,213 %** de las palabras de train (1.066 de 500.000) tiene puntuación interna que no se cortó:
`bonino.¡salud`, `decía:“regla`, `eisenhower...¡el`, `a.3`, `uno-a-uno.¿qué`. `CLAUDE.md` dice que la v4 corta
"cualquier racha con puntuación entre letras", pero se escapan los casos que mezclan `¡ ¿ " … :` o un dígito. No
cambia ningún resultado, pero conviene avisarle al grupo. **a.ii no las limpia**: si el test de la cátedra trae
artefactos parecidos, conviene que el modelo los haya visto.
