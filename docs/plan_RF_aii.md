# TP II — Plan del modelo a.ii: Random Forest con atributos a mano

Punto a.ii de la consigna: **algoritmo clásico, no secuencial, sin usar embeddings**, con atributos "a la antigua"
(`#vocales`, `#acentos`, ...). Es el espejo de a.i, que usa el promedio de los
embeddings de mBERT sobre **las mismas filas**, así que la comparación aísla una sola cosa: *qué tan lejos llega la
forma de la palabra frente a su embedding*.

**Implementado** en `scripts/rf.py` (`--modelo a.ii`; las corridas en cadena, en `scripts/correr_rf.py`), que reemplaza
al notebook `notebooks/modelo-a-ii.ipynb` con el mismo formato que las RNN (`scripts/rnn.py`). Los resultados están en
`docs/resultados_RF_aii.md` y la búsqueda de hiperparámetros, común con a.i, en `docs/barrido_RF.md`.

## 1. Qué se compara y contra qué

| Modelo | Entrada | ini | fin | cap | promedio |
| --- | --- | --- | --- | --- | --- |
| a.i (hecho) | promedio de embeddings mBERT (768) | 0,638 | 0,358 | 0,612 | 0,536 |
| **a.ii (este plan)** | **11 atributos a mano** | **0,629** | **0,305** | **0,396** | **0,444** |
| c BiRNN `B9_capas3` (hecho) | secuencia de embeddings | 0,851 | 0,769 | 0,847 | 0,822 |

Sin búsqueda de hiperparámetros; con la búsqueda (`docs/barrido_RF.md`), a.i 0,544 y a.ii 0,445. Las tres se miden igual: F1 macro a nivel palabra (2 / 4 / 4 clases) sobre el **conjunto común de val** (las ~203 mil
palabras de `data/processed/rf/val_palabras.parquet`), con `scripts/metricas.py`. **El test no se toca**: ningún
modelo del grupo se evaluó ahí todavía, y esa pasada se hace una sola vez, al final y para los cuatro modelos a la
vez, cuando el grupo lo coordine.

a.i y a.ii se entrenan y evalúan con el mismo script (`scripts/rf.py`), así que comparten la carga de datos, las
métricas (`metricas.py`), los artefactos y el protocolo de búsqueda de hiperparámetros: lo único que cambia es la
entrada.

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

## 4. Los atributos (cerrados el 2026-11-12)

**11 atributos.** Diez salen de la forma de la palabra; el único que no es `n_tokens`. Ninguno mira el corpus,
listas de palabras, vecinos, posición ni metadatos. Los porcentajes de la columna "medido" son sobre train.

### Forma de la palabra (10)

| # | Atributo | Tipo | Definición | Medido |
| --- | --- | --- | --- | --- |
| 1 | `largo` | entero | cantidad de caracteres | `cap 3` promedia 3,33 letras y `cap 2` 9,46, contra 4,7–5,6 del resto |
| 2 | `prop_vocales` | float 0–1 | vocales / caracteres | 0,40 en `cap 3` y 0,38 en `cap 2`, contra 0,47 en `cap 0` |
| 3 | `n_acentos` | entero | cuenta de `á é í ó ú ü` | el 36,1 % de las que abren pregunta llevan tilde, contra el 11,6 % del resto; `cap 3` promedia 0,010 acentos contra 0,158 de `cap 0` |
| 4 | `pos_tilde` | categórica 0–3 | dónde cae la tilde: 0 ninguna · 1 aguda · 2 grave · 3 esdrújula o más | **el mejor atributo para `¿`**: el 65,1 % de las de tilde grave abren pregunta (base 13,5 %). Son `cómo`, `dónde`, `cuándo`, `cuánto` |
| 5 | `racha_consonantes` | entero | racha consonántica más larga | siglas y extranjerismos |
| 6 | `prop_letras_distintas` | float 0–1 | letras únicas / largo | con valores bajos, el 62,5 % son `cap 3` (`ee`, `uu`, `ii`, `xx`) |
| 7 | `doble_consonante_extranjera` | booleano | contiene `ss pp tt ff mm kk gg bb dd vv zz hh jj ww yy` (en español solo existen `ll rr cc nn`) | 1,3 % de las palabras, y el 96 % de ellas lleva alguna mayúscula: 32,6 % `cap 2` (base 5,9 %) |
| 8 | `termina_en_mente` | booleano | termina en `mente` | adverbios |
| 9 | `termina_en_cion` | booleano | termina en `ción` o `ciones` | sustantivos abstractos (se toma el morfema, no solo el singular) |
| 10 | `termina_en_ez` | booleano | termina en `ez` | apellidos (`pérez`, `lópez`) y sustantivos (`vejez`) |

Sobre `pos_tilde`: es la posición de la **tilde escrita**, no la de la sílaba tónica. La distinción importa y está
medida: el acento prosódico (deducible por la regla de acentuación) queda casi plano para las preguntas (8,4–9,9 %
contra 13,5 % de base), porque en español la tilde no marca solo la tonicidad sino la **función** de la palabra
(`cómo` interrogativo contra `como` comparativo). Por eso se usa la tilde y se descarta el acento prosódico.

### Tokenización (1)

| # | Atributo | Tipo | Definición | Medido |
| --- | --- | --- | --- | --- |
| 11 | `n_tokens` | entero | en cuántos subtokens de mBERT se parte la palabra (viene en el parquet) | `cap 2` promedia 3,88 subtokens contra 1,46–1,95 del resto. Confirmado por el grupo el 2026-11-13 |

### Medidos y descartados

Quedan acá con sus números para no volver a medirlos, y porque sirven para el póster (qué se probó y por qué no
entró):

| Candidato | Medido | Por qué no entró |
| --- | --- | --- |
| Diccionario del train (frecuencia de cada etiqueta por palabra) | cubriría el 93,9 % de val | se parece a memorizar un diccionario, no a describir la palabra |
| `log_freq` (frecuencia de la palabra en train) | — | misma razón: es una tabla del corpus |
| `clase_funcional` (interrogativo / artículo / pronombre / auxiliar) | — | lista de palabras, no atributo de la forma |
| `tiene_letra_rara` (`k`, `w`, `ç`, `sh`, `ck`, `th`) | — | decisión del usuario |
| `tiene_apostrofo`, `tiene_guion` | el 42,2 % de las `cap 2` tienen uno de los dos | decisión del usuario; era el marcador más directo de `cap 2` |
| `prop_digitos` | — | decisión del usuario |
| `es_numero_romano` (estricto) | 1,2 % de las palabras, y el **99,1 %** de ellas son `cap 3` | queda disponible si `cap 3` sale mal |
| `termina_en_vocal_acentuada` | 43,7 % abren `¿` y 28,1 % cierran `?` (base 13,5 y 15,7) | único candidato que movía `fin = ?`; queda disponible |
| `tiene_enie` | `cap 3` cae de 13,4 % a 0,5 % | queda disponible |
| `n_silabas` | `cap 3` 0,98 contra `cap 2` 3,06 | redundante con `largo` × `prop_vocales` |
| `sin_vocales` | 56,7 % son `cap 3` | ya lo da `prop_vocales = 0` |
| `racha_vocales` | 1,03–1,40 entre clases | plano |
| `racha_misma_letra` | 1,04–1,24 entre clases | plano |
| `alternancia_cv` | `cap 3` 0,43 contra `cap 0` 0,81 | casi lo mismo que `prop_vocales` + `racha_consonantes` |
| `termina_en_s`, `termina_en_vocal` | 4,4 y 4,2 % de `cap 2` (base 5,9) | planos |
| Sufijos y prefijos de 3 letras (top-K) | — | alta cardinalidad; reemplazados por las tres banderas |
| Posición en la ventana | el 92 % de los bordes caen en fin de oración | inflaría el F1 de val y puede no transferir al test; solo como ablación |
| `corpus` | — | metadato que en el test no existe |

### Consecuencias, que hay que escribir en el póster

Están medidas sobre los datos reales, no son una sospecha:

- **`cap 0` y `cap 1` son indistinguibles por la forma**: 0,47 contra 0,46 de proporción de vocales, 5,63 contra
  4,66 letras, 1,46 contra 1,52 subtokens. `cap 1` es sobre todo "primera palabra de la oración", que la palabra
  aislada no puede ver.
- **`fin` tampoco se ve en la forma**: las cuatro clases están entre 4,50 y 6,15 letras de promedio. Las palabras
  que cierran pregunta en los datos son `tal`, `vas`, `pasa`, `bien`, `eso`, `jueves`: palabras cualquiera.
- **Donde a.ii puede competir, e incluso ganarle a a.i, es en `cap 2` y `cap 3`**, que son propiedades visibles de
  la palabra, y en `¿` gracias a `pos_tilde`.
- Por lo tanto **a.ii va a quedar por debajo de a.i en el promedio**, y la discusión del póster es *por qué*: el
  promedio de embeddings es una representación léxica que distingue `madrid` de `mañana`, y once números de
  superficie no.

## 5. Modelo

Tres `RandomForestClassifier` independientes, uno por tarea (`ini`, `fin`, `cap`), igual que a.i: mismo diseño, así
la comparación mide los atributos y nada más. Predicción = `argmax`, sin corregir priors (convención de
`metricas.py`).

**Configuración base**: la del notebook de a.i, `n_estimators=100`, `max_depth=20`, `min_samples_split=5`,
`random_state=2026`, `n_jobs=-1`. Con ella se corren A1 y A2.

**Con búsqueda de hiperparámetros** (corridas A1hp y A2hp), con **el mismo protocolo que a.i**, para que la
comparación entre los dos siga midiendo "embeddings contra atributos a mano" y no "uno está ajustado y el otro no".
El protocolo está en `scripts/barrido_rf.py` y se explica en `docs/barrido_RF.md`: 21 candidatos (la base más 20
sorteados de `max_depth`, `min_samples_leaf`, `max_features` y `class_weight`), una primera etapa con 100 mil palabras
de train, una segunda con todo train para los 3 mejores de cada tarea más la base, y elección por F1 macro en val.
Con 11 atributos cada modelo tarda ~10 s, así que cada barrido de a.ii lleva ~2 minutos.

## 6. Corridas planificadas

Todas las corre `scripts/correr_rf.py --modelo a.ii` (~10 min en CPU; retoma las que ya están).

| # | Corrida | Atributos | Qué responde |
| --- | --- | --- | --- |
| A0 | Línea base trivial (clase mayoritaria por tarea) | — | el piso: cuánto da no hacer nada |
| A1 | Solo forma de la palabra | 10 | ¿cuánto se saca de la pura forma? Es además el a.ii "sin tocar nada de BERT" |
| A2 | A1 + `n_tokens` | 11 | **← a.ii completo**; la diferencia con A1 es exactamente el costo de sacar `n_tokens` si el grupo lo rechaza |
| A1hp | A1 con búsqueda de hiperparámetros | 10 | el a.ii "sin nada de BERT", ajustado |
| A2hp | A2 con búsqueda de hiperparámetros | 11 | **← a.ii ajustado**, el par de a.i ajustado (`embeddings_hp`) |
| — | Curva de aprendizaje (10k → 500k), importancias por permutación y errores | — | `--analisis` en A2 y A2hp |
| A3 | Ablación: A2 + posición en la ventana | 13 | **no se corrió** (medir el artefacto de los bordes) |
| — | **Test** | — | **no se corre**: queda para una pasada única de todo el grupo, al final |

Cada corrida (salvo A0, que es el piso) registra una fila con `metricas.registrar` en `resultados/modelos.csv`
(`RF a.ii A2_forma_tokens`, etc.) y guarda reporte, F1 por clase, confusión y F1 por corpus en
`resultados/rf_aii/<corrida>/`, imitando lo que hace `scripts/rnn.py` con `resultados/rnn/`. Las de barrido guardan
además `barrido.csv` (el F1 de cada candidato en cada etapa) y las de `--analisis`, `importancias.csv`, `curva.csv`,
`errores.txt` y tres figuras en `docs/figuras/rf_aii_<corrida>_*.png`.

## 7. Evaluación y análisis

Todo con `scripts/metricas.py`: `f1_tareas`, `f1_por_clase`, `reporte`, `matrices_confusion`, `por_grupo` (por
corpus) y `registrar`. Para el póster, además:

- **Comparación por clase contra a.i**: dónde gana cada uno. Hipótesis medible: a.ii gana en `cap 2`, `cap 3` y
  `¿`, y pierde en `cap 1` y en `fin`.
- **Importancia de atributos** por permutación sobre val (no la impureza de sklearn, que infla las de alta
  cardinalidad): el gráfico que explica qué atributo sirve para qué tarea. Con 11 atributos interpretables, es de
  los gráficos más fáciles de defender del póster.
- **Análisis de errores cualitativo**, cruzando con `val_palabras.parquet`, al estilo de la sección 5 de a.i.
- **Preguntas del póster**: "¿qué clase le costó más a qué modelo?" se contesta con la tabla de F1 por clase de los
  cuatro modelos; y a.i y a.ii son **tres modelos separados** por construcción, así que son el término de
  comparación del multitarea de la RNN.

## 8. Archivos

| Archivo | Qué es |
| --- | --- |
| `scripts/atributos.py` | **única fuente de los atributos**: `atributos(palabras, n_tokens=None)` → DataFrame de 10 u 11 columnas, y `python scripts/atributos.py` corre sus pruebas (al estilo de `etiquetas.py` y `metricas.py`) |
| `scripts/rf.py` | **el modelo** (a.i y a.ii): entrena, evalúa, guarda artefactos, registra; `--barrido`, `--analisis` |
| `scripts/correr_rf.py` | corre en cadena las corridas de a.i y a.ii (retoma las terminadas) |
| `scripts/barrido_rf.py` | **única fuente** del protocolo de búsqueda de hiperparámetros, común a a.i y a.ii |
| `notebooks/modelo-a-ii.ipynb` | la versión original en notebook (A0–A2, sin búsqueda); reemplazada por `scripts/rf.py` |
| `docs/barrido_RF.md` | protocolo y resultados de la búsqueda de hiperparámetros de a.i y a.ii |
| `docs/plan_RF_aii.md` | este plan |
| `docs/resultados_RF_aii.md` | tabla de corridas y conclusiones, al estilo de `resultados_biRNN.md` |
| `resultados/rf_aii/<corrida>/` | reporte, F1 por clase, confusión, F1 por corpus |

`atributos.py` aparte del modelo no es burocracia: el CSV de predicciones del test de la cátedra se genera con
las mismas funciones.

## 9. Lo que falta para el entregable final

Para predecir sobre el CSV de la cátedra, a.ii necesita **reconstruir la palabra a partir de los tokens** (pegar
los `##`) para poder calcular los atributos. Eso choca con la pregunta abierta del grupo (`docs/notas.md`): hay
palabras donde un token que no es el primero no empieza con `##` (`mcdonald's` → `m ##c ##dona ##ld ' s`, `40,000`,
`estado-nación`). El lector del CSV de test es **compartido** con a.i, la RNN y la BiRNN, y conviene escribirlo una
sola vez (está en los pendientes de `CLAUDE.md`). a.ii aporta el requisito extra de necesitar el *texto* de la
palabra, no solo sus índices.

## 10. Decisiones abiertas

1. **¿Cuándo se evalúa en test?** a.ii no lo evalúa por su cuenta. Hay que coordinar con el grupo una pasada
   única para los cuatro modelos, al final, para que la tabla del póster sea homogénea.
2. **¿Qué fila va al póster, A2 o A2hp?** La búsqueda mejora a.ii en +0,0015 (solo en `ini`), dentro de lo que
   se espera por elegir con val. Lo coherente es reportar el par ajustado de los dos modelos (A2hp y a.i
   `embeddings_hp`) o el par sin ajustar, nunca mezclados. Ajustados: a.i 0,544 y a.ii 0,445. Ver `docs/barrido_RF.md`.

**Cerradas**: `n_tokens` **se usa** (confirmado por el grupo el 2026-11-13); las filas de a.i están en
`resultados/modelos.csv`; **se barren hiperparámetros en los dos modelos clásicos**, con el mismo protocolo
(2026-11-13).

## 11. Anexo: defecto de datos encontrado el 2026-11-12

El **0,213 %** de las palabras de train (1.066 de 500.000) tiene puntuación interna que no se cortó:
`bonino.¡salud`, `decía:“regla`, `eisenhower...¡el`, `a.3`, `uno-a-uno.¿qué`. `CLAUDE.md` dice que la v4 corta
"cualquier racha con puntuación entre letras", pero se escapan los casos que mezclan `¡ ¿ " … :` o un dígito. No
cambia ningún resultado, pero conviene avisarle al grupo. **a.ii no las limpia**: si el test de la cátedra trae
artefactos parecidos, conviene que el modelo los haya visto.
