# Notas y decisiones abiertas — TP II

Documento de trabajo: resumen de la consigna, lo verificado con mBERT y lo que **todavía** hay que decidir. Lo ya
decidido sobre los datos (corpus, filtros, duplicados, división, instancias, mapeo de signos) está en
`docs/plan_datos.md`.

## Resumen de la consigna

- Entrada: texto en minúsculas y sin puntuación, tokenizado con `bert-base-multilingual-cased`.
  Una instancia puede tener **parte de una o varias oraciones**.
- Salida: CSV con una fila por **token**:
  `instancia_id,token_id,token,punt_inicial,punt_final,capitalización`.
  - `punt_inicial`: `¿` o vacío, en el **primer** token de la palabra.
  - `punt_final`: `,` `.` `?` o vacío, en el **último** token de la palabra. La coma va entre comillas en el CSV.
  - `capitalización`: 0–3, en **todos** los tokens de la palabra.
- Embeddings: solo la tabla **estática** `model.embeddings.word_embeddings` (sin las capas Transformer).
- Evaluación: F1 macro por tarea, **a nivel palabra**: inicial sobre 2 clases, final sobre 4 y
  capitalización sobre 4.
- Modelos mínimos:
  - (a) clásico (ej. RF): i) con el promedio de embeddings de la palabra, ii) con atributos hechos a mano;
  - (b) RNN (LSTM/GRU);
  - (c) RNN bidireccional.
  - Opcionales, consultando antes: fine-tuning de BERT o la API de un LLM.
- Entregables:
  - CSV de predicciones;
  - código de entrenamiento, inferencia y evaluación;
  - póster en PDF (dataset, arquitecturas, resultados, discusión). Preguntas sugeridas: ¿conviene compartir
    pesos entre tareas? ¿Qué clase le costó más a qué modelo?

## Cómo se evalúa (src/tp2/metricas.py)

- Todo por palabra. En la RNN, `¿` sale del primer token de la palabra y el signo final del último (ahí están las
  etiquetas); la capitalización sale del último token en la unidireccional y del promedio de todos en la
  bidireccional (`rnn.regla_cap`).
- F1 macro por tarea con las clases fijas: `ini` 2, `fin` 4, `cap` 4. Una clase que no aparece ni en la verdad ni en
  la predicción (pasa en subconjuntos chicos, por ejemplo un corpus sin `¿`) queda afuera del promedio en vez de
  contar como 0 (`zero_division=nan`). Sobre val o test completos da lo mismo que `average="macro"`.
- El promedio de los tres F1 sirve para ordenar modelos; en el póster van los tres.
- La predicción es el argmax de las probabilidades, sin corregir priors (corregirlos empeoraba el F1 macro). Si se
  usan umbrales por clase, se eligen en una parte de val y se reportan en la otra.
- Conjunto común: las palabras de `data/processed/rf/val_palabras.parquet` (1 de cada 50 de val, ~203 mil). El RF se
  evalúa ahí; la RNN predice las ventanas completas y se queda con esas palabras (`rnn.indices_muestra_rf`). Desde el
  14/11 la RNN también se evalúa en todo val. Test no se mira hasta el final.
- `registrar` agrega una fila por modelo a `resultados/modelos.csv`.

## Ya verificado

- El etiquetado a nivel token reproduce **exactamente** el CSV de ejemplo de la consigna (IDs incluidos), y
  la reconstrucción del texto devuelve el original.
- El segundo ejemplo de capitalización de la consigna (`me g ##ust ##ar ##ía i ##r … na ##sa`) **no** coincide
  con el tokenizador real (`me gu ##star ##ía ir … nasa`). Es ilustrativo; las etiquetas esperadas no cambian.
- La tabla de embeddings (119.547 × 768, 367 MB) está en `data/processed/mbert_word_embeddings.npy`. Con eso
  alcanza para RF y RNN (`nn.Embedding.from_pretrained(..., freeze=True)`), sin cargar `BertModel`.
- El ejemplo de la consigna conserva el apóstrofo dentro de la palabra (`mcdonald's` → `m ##c ##dona ##ld ' s`): la
  entrada del test probablemente conserva los signos internos. Por eso el modelo se entrena con ellos (ver "Puntos
  dentro de las palabras" en `plan_datos.md`).

## Preguntas para los docentes

- **¿Cómo agrupan los tokens en palabras para evaluar?** Hay palabras donde un token que no es el primero no empieza
  con `##` (`mcdonald's`, `40,000`, `estado-nación`). Si el evaluador agrupa por `##`, la puntuación final y la
  capitalización de esas palabras podrían caer en el token equivocado.
- **¿Las abreviaturas llevan `.` en sus etiquetas?** Nosotros sí se lo ponemos (`Sr.`, `EE.UU.` → `ee` `.` `uu` `.`).
- **¿Cómo vienen los números y las siglas en el texto de entrada?** (`40.000`, `40000`, `ee.uu`, `ee uu`). Nosotros
  entrenamos con el punto de los números pasado a coma y las siglas partidas en palabras.

## Decisiones abiertas

### Puntuación

- **`:` y `;`.** Hoy no llevan etiqueta y quedan así por ahora: no hay problema en que aparezcan dentro de una frase.
  El texto limpio los conserva, así que cambiarlos después es tocar `MAPEO` en `src/tp2/etiquetas.py`. Dato para
  decidir: `:` es frecuente en GlobalVoices (9,4 cada 1000 palabras; 8,8 % de sus líneas terminan en `:`).
- **`¡…!` → `.`** hace que las exclamaciones cuenten como oraciones normales. Revisar con los resultados.

### Palabras "raras"

Ya resuelto: los puntos dentro de las palabras (siglas, abreviaturas, números; ver `plan_datos.md`). Falta:

- **Guiones** (`estado-nación`, `6-3`) y **apóstrofos** (`mcdonald's`): quedan como una palabra con el signo adentro.
- **`[UNK]`**: con apóstrofos o rayas tipográficas pegadas (`o’brien`, `pemex–méxico`) el tokenizador devuelve
  `[UNK]` para la palabra entera. Son muy pocos (1.841 en 33,4 M tokens de train, 0,006 %). Se podrían normalizar
  (`’` → `'`, `–` → `-`) si el test de la cátedra viene igual; por ahora quedan.
- **Capitalización 2** (`McDonald's`, `iPhone`): la consigna sugiere un diccionario de formas vistas en
  entrenamiento. Falta definir qué hacer con las palabras no vistas.
- Mientras tanto, el modelo aprende a nivel token tal como lo pide la consigna: `?` en el último token,
  capitalización en todos.

### Modelado

- **Embeddings "cased" con entrada en minúscula.** El modelo solo ve tokens en minúscula, y `presidente` y
  `Presidente` tienen vectores distintos. Hay palabras comunes que no son un token entero (`hola` → `hol ##a`), así
  que el embedding de una palabra puede depender mucho de sus subtokens. Para el RF (a.i) se usa el promedio de los
  tokens de la palabra.
- **Desbalance + F1 macro.** Las clases raras pesan igual que las comunes. En la mezcla de train (antes del muestreo
  estratificado): `¿` 1,3 %, `?` 1,3 %, capitalización 2 0,12 %, capitalización 3 0,37 %
  (`resultados/analisis_datos_limpios/4_distribucion_mapeada_pct.csv`). Opciones: pesos de clase en la pérdida,
  sobremuestreo, umbrales por clase.
- **Compartir pesos entre tareas** (pregunta del póster): comparar un modelo multitarea (un encoder y tres cabezas)
  contra tres modelos separados. El benchmark del notebook de pruebas ya usa la versión multitarea. Diagramas en
  `docs/diagramas/`.
- **Pesos por corpus:** ajustarlos con la validación por corpus una vez que haya modelos.

## Infraestructura

- **CPU local** (i5-1235U, 24 GB, sin GPU): LSTM de 128 ≈ 24–39 mil tokens/s entrenando; BiLSTM de 256 ≈
  6,5–8 mil. Una época con ~1 M de líneas tardaría entre ~20 min y ~1,5 h. Local sirve para depurar y para
  experimentos con subconjuntos; los entrenamientos completos, en Colab con GPU.
- **Entorno**: Python 3.14, torch 2.12 (CPU), transformers 5.22, `ftfy` (lo usa `src/tp2/filtros.py`).
