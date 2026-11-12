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

## 4. Los atributos

Objetivo: **entre 10 y 15 atributos**, todos interpretables y defendibles de memoria en la devolución.

### Bloque A — forma de la palabra (9)

| # | Atributo | Tipo | Definición operativa | Para qué sirve |
| --- | --- | --- | --- | --- |
| 1 | `largo` | entero | cantidad de caracteres | siglas y monoletras (`cap 1` incluye palabras de 1 letra); correlaciona con rareza |
| 2 | `prop_vocales` | float 0–1 | vocales / letras | separa siglas (`pbi`, `fmi`, `onu` → `cap 3`) de palabras españolas |
| 3 | `n_acentos` | entero | cuenta de `á é í ó ú ü` | marca palabra española y, sobre todo, **interrogativos** (`qué`, `cómo`, `dónde`, `cuándo`, `quién`, `cuál`) → `ini` |
| 4 | `racha_consonantes` | entero | racha consonántica más larga | siglas y extranjerismos |
| 5 | `prop_digitos` | float 0–1 | dígitos / caracteres | números → `cap 0`, y frecuentes antes de coma (fechas, enumeraciones) |
| 6 | `signo_interno` | categórica (nada / `'` / `-` / `,`) | primer signo interno que aparece | casi el único indicio directo de **`cap 2`** (`mcdonald's`) y de compuestos (`estado-nación`) |
| 7 | `tiene_letra_rara` | booleano | contiene `k`, `w`, `ç` o los dígrafos `sh`, `ck`, `th` | extranjerismos y nombres propios → `cap 1/2/3` |
| 8 | `sufijo3` | categórica top-K | últimas 3 letras (`otro` si no está entre las K más frecuentes de train) | **el clásico del etiquetado morfosintáctico**: `-ción`, `-mente`, `-ar/-er/-ir`, `-ez`, plural `-s`; da categoría gramatical sin diccionario |
| 9 | `prefijo2` | categórica top-K | primeras 2 letras | `mc`, `des`, `in`, `re`; también apellidos extranjeros |

### Bloque B — rareza (2)

| # | Atributo | Tipo | Definición operativa | Para qué sirve |
| --- | --- | --- | --- | --- |
| 10 | `n_tokens` | entero | en cuántos subtokens de mBERT se parte la palabra (ya está en el parquet) | proxy fuerte de "palabra rara / nombre propio / sigla", y está disponible en el test (viene tokenizado) |
| 11 | `log_freq` | float | `log(1 + veces que la palabra aparece en el pool de train)` | separa palabra común de nombre propio; `0` = no vista |

### Bloque C — listas cerradas (1)

| # | Atributo | Tipo | Definición operativa | Para qué sirve |
| --- | --- | --- | --- | --- |
| 12 | `clase_funcional` | categórica | interrogativo / artículo-preposición-conjunción / pronombre / auxiliar (`ser`, `estar`, `haber`) / otra | el grupo "interrogativo" es la señal más directa para `¿`; las funcionales casi nunca son `cap`≠0 ni llevan `.` |

Las listas son fijas y cortas (~150 palabras en total), escritas a mano en `scripts/atributos.py`.

### Bloque D — diccionario del train (3 atributos, 4 columnas) · **decisión abierta**

Es el **"diccionario de palabras vistas en entrenamiento" que la propia consigna sugiere** para `cap 2`, generalizado
a las tres tareas: para cada palabra, con qué frecuencia apareció con cada etiqueta en train.

| # | Atributo | Tipo | Definición operativa | Para qué sirve |
| --- | --- | --- | --- | --- |
| 13 | `p_mayuscula` | float | proporción de veces que la palabra apareció con `cap`≠0 en train | `madrid` ≈ 1, `este` ≈ 0,1 → lo más informativo para `cap` |
| 14 | `p_apertura` | float | proporción de veces que llevó `¿` delante | `ini` |
| 15 | `p_punto`, `p_coma` | float ×2 | proporción de veces que llevó `.` o `,` detrás | `fin`; es lo máximo que se puede hacer para `fin` sin ver el vecino |

Cómo se calcula, para que sea honesto:

- Una pasada por `instancias/train.parquet` etiquetando con `scripts/etiquetas.py` (la única fuente de etiquetas), que
  acumula **conteos** por palabra: `n`, `n_cap1`, `n_cap2`, `n_cap3`, `n_ini`, `n_coma`, `n_punto`, `n_pregunta`.
  Se cachea en `data/processed/rf/diccionario_train.parquet` (~25 M palabras → unas cuantas cientos de miles de
  entradas únicas).
- **Solo del split de train.** Nunca de val/test.
- **Leave-one-out en las filas de train**: a cada fila se le resta su propia etiqueta del conteo antes de dividir, para
  que las palabras vistas una sola vez no se autodelaten y el RF no aprenda a copiar la etiqueta.
- **Suavizado aditivo** hacia el prior global (`m ≈ 5`), así una palabra vista 2 veces no da una probabilidad de 1,0.
- Palabra no vista en train → se queda con el prior global; el caso se reconoce igual por `log_freq = 0`.

Lo que está en juego: este bloque es casi con seguridad lo que hace que **a.ii le gane a a.i** (el argumento lindo del
póster: atributos a mano bien hechos superan al promedio de embeddings estáticos). El contraargumento es que convierte
parte del RF en una tabla de consulta. Por eso el plan mide las dos versiones.

### Lo que queda afuera, y por qué

- **Posición en la ventana** (`palabra_idx`, `palabra_idx / n_palabras`). `armar_instancias.py` corta el **92 % de los
  bordes en fin de oración**, así que "última palabra de la ventana" equivale casi siempre a "fin de oración": subiría
  el F1 de val de forma artificial y no sabemos si el test de la cátedra viene cortado igual. Se mide **solo como
  ablación documentada** (corrida A6b), nunca en el modelo principal.
- **`corpus`**: metadato que en el test no vamos a tener.
- **Listas ad hoc** tipo "palabras que suelen llevar coma" (`embargo`, `además`, `ejemplo`): el bloque D las aprende
  sola y mejor.
- **Promedio de embeddings, o cualquier función de ellos**: es a.i.

### Cómo entran las categóricas en el RF

`RandomForestClassifier` de sklearn no tiene soporte nativo de categóricas. `sufijo3`, `prefijo2`, `signo_interno` y
`clase_funcional` se codifican **ordinal con tope de cardinalidad**: se quedan las K categorías más frecuentes de train
(K ≈ 300 para `sufijo3`, ≈ 200 para `prefijo2`) y el resto va a `otro`. El orden es arbitrario, pero los árboles
profundos lo parten sin problema, y mantiene el conteo en 15 columnas. La alternativa (one-hot) daría particiones más
limpias pero infla a cientos de columnas y rompe el "10 a 15 atributos" (ver decisión abierta 3).

## 5. Modelo

Tres `RandomForestClassifier` independientes, uno por tarea (`ini`, `fin`, `cap`), igual que a.i: mismo diseño, así la
comparación mide los atributos y nada más. Predicción = `argmax`, sin corregir priors (convención de `metricas.py`).

Punto de partida de hiperparámetros, el de a.i: `n_estimators=100`, `max_depth=20`, `min_samples_split=5`,
`random_state=2026`, `n_jobs=-1`. Con 15 atributos en vez de 768 el entrenamiento es mucho más rápido (estimado
decenas de segundos por tarea, contra ~100 s de a.i), así que hay margen para barrer de verdad:

| Hiperparámetro | Valores a probar | Por qué |
| --- | --- | --- |
| `n_estimators` | 100 → 300 | con pocos atributos, barato |
| `max_depth` | 20, 30, `None` | las categóricas ordinales necesitan profundidad |
| `min_samples_leaf` | 1, 5, 20 | control de sobreajuste con `log_freq` y el bloque D |
| `max_features` | `sqrt`, 0,5 | con 15 atributos, `sqrt` (≈4) puede ser demasiado poco |
| `class_weight` | `None`, `balanced_subsample` | train ya viene balanceado por la clase más rara, así que `None` es la base |

## 6. Corridas planificadas

Cadena incremental, al estilo de `docs/plan_biRNN.md`: cada corrida parte de la mejor y el cambio se queda si sube el
F1 promedio. Todo en CPU local; el total estimado está muy por debajo de una hora.

| # | Corrida | Atributos | Qué responde |
| --- | --- | --- | --- |
| A0 | Línea base trivial (clase mayoritaria por tarea) | — | el piso: cuánto da no hacer nada |
| A1 | Bloque A | 9 | ¿cuánto se saca de la pura forma de la palabra? |
| A2 | A + B | 11 | ¿cuánto agrega la rareza (`n_tokens`, `log_freq`)? |
| A3 | A + B + C | 12 | ¿cuánto agregan las listas cerradas? **← a.ii "puro"** |
| A4 | A + B + C + D | 15 | ¿cuánto agrega el diccionario del train? **← a.ii completo** |
| A5 | Barrido de hiperparámetros sobre el mejor de A3/A4 | — | ¿cuánto queda por ajuste y cuánto por atributos? |
| A6a | Ablación: el mejor sin `n_tokens` | −1 | defender la decisión abierta 2 |
| A6b | Ablación: el mejor + posición en la ventana | +2 | medir el artefacto de los bordes, y documentarlo |
| A7 | Curva de aprendizaje (10k → 500k) e importancias | — | espejo de la sección 7 de a.i; permutation importance para el póster |
| A8 | **Test, una sola vez**, con el modelo elegido | — | número final del póster |

Cada corrida registra una fila con `metricas.registrar` en `resultados/modelos.csv` (modelo `RF a.ii A4`, etc.) y
guarda reporte, F1 por clase, confusión y F1 por corpus en `resultados/rf_aii/<corrida>/`, imitando lo que ya hace
`scripts/rnn.py` con `resultados/rnn/`.

## 7. Evaluación y análisis

Todo con `scripts/metricas.py`: `f1_tareas`, `f1_por_clase`, `reporte`, `matrices_confusion`, `por_grupo` (por corpus)
y `registrar`. Para el póster, además:

- **Comparación por clase contra a.i**: dónde gana cada uno. Hipótesis: a.ii gana en `cap 2` y `cap 3` (morfología y
  diccionario) y empata o pierde en `cap 1` y en `fin` (necesitan contexto).
- **Importancia de atributos** (permutation importance sobre val, no la impureza de sklearn, que infla las de alta
  cardinalidad) → el gráfico que explica qué atributo sirve para qué tarea.
- **Análisis de errores cualitativo**: igual que la sección 5 de a.i, cruzando con `val_palabras.parquet` (palabras más
  frecuentes con falso positivo de `¿`, ejemplos de `cap 2`, etc.).
- **Respuesta a las preguntas del póster**: "¿qué clase le costó más a qué modelo?" se contesta con la tabla de F1 por
  clase de los cuatro modelos (a.i, a.ii, RNN, BiRNN), y "¿conviene compartir pesos entre tareas?" tiene acá un dato
  útil: a.i y a.ii usan **tres modelos separados** por construcción, así que son el término de comparación del
  multitarea de la RNN.

## 8. Archivos

| Archivo | Qué es |
| --- | --- |
| `scripts/atributos.py` | **única fuente de los atributos**: una función por bloque, `atributos(palabras, n_tokens, diccionario)` → DataFrame, las listas cerradas, el armado y la caché del diccionario de train, y `python scripts/atributos.py` corre sus pruebas (al estilo de `etiquetas.py` y `metricas.py`) |
| `notebooks/modelo-a-ii.ipynb` | entrenamiento, corridas A0–A8, evaluación, confusiones, importancias y análisis de errores |
| `docs/plan_RF_aii.md` | este plan |
| `docs/resultados_RF_aii.md` | tabla de corridas y conclusiones, al estilo de `resultados_biRNN.md` |
| `resultados/rf_aii/<corrida>/` | reporte, F1 por clase, confusión, F1 por corpus |
| `data/processed/rf/diccionario_train.parquet` | caché del bloque D (no se versiona; `data/` está en `.gitignore`) |

`atributos.py` aparte del notebook no es burocracia: el CSV de predicciones del test de la cátedra se genera con las
mismas funciones, y ahí hay un pendiente del grupo del que a.ii depende.

## 9. Lo que falta para el entregable final

Para predecir sobre el CSV de la cátedra, a.ii necesita **reconstruir la palabra a partir de los tokens** (pegar los
`##`) para poder calcular los atributos. Eso choca con la pregunta abierta del grupo (`docs/notas.md`): hay palabras
donde un token que no es el primero no empieza con `##` (`mcdonald's` → `m ##c ##dona ##ld ' s`, `40,000`,
`estado-nación`). O sea: el lector del CSV de test es **compartido** con a.i, la RNN y la BiRNN, y conviene escribirlo
una sola vez (está en los pendientes de `CLAUDE.md`). a.ii aporta el requisito extra de necesitar el *texto* de la
palabra, no solo sus índices.

## 10. Decisiones abiertas

1. **¿Entra el bloque D (diccionario del train)?** Recomendado: sí, y se reportan A3 (sin D) y A4 (con D), que es
   justamente la ablación interesante. Cuesta un entrenamiento más, que son minutos.
2. **¿Vale `n_tokens`?** La consigna dice "sin utilizar embeddings", y `n_tokens` sale del *tokenizador*, no de la
   tabla de embeddings; además el test viene tokenizado, así que está disponible en inferencia. Recomendado: sí, con
   la ablación A6a para poder defenderlo.
3. **¿Cómo entran `sufijo3` y `prefijo2`?** Recomendado: top-K + ordinal (mantiene 15 atributos). Alternativas:
   one-hot de los más frecuentes (más limpio para el árbol, cientos de columnas) o reemplazarlos por un puñado de
   banderas a mano (`termina en -mente`, `-ción`, `-s`, `-ez`, infinitivo) — más legible, algo menos potente.
4. **¿Agregamos las filas de a.i a `resultados/modelos.csv`?** Hoy la tabla del póster solo tiene RNN y BiRNN.
