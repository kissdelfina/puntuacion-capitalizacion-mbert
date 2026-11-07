# Notas, decisiones pendientes e ideas — TP II

Documento de trabajo. Junta lo que salió del análisis exploratorio
(`notebooks/analisis_distribucion_clases.ipynb`) y de las pruebas con mBERT
(`notebooks/pruebas_bert_local.ipynb`), y lo que todavía hay que decidir.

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

## Ya verificado

- El etiquetado a nivel token reproduce **exactamente** el CSV de ejemplo de la consigna (IDs incluidos), y
  la reconstrucción del texto devuelve el original.
- El segundo ejemplo de capitalización de la consigna (`me g ##ust ##ar ##ía i ##r … na ##sa`) **no** coincide
  con el tokenizador real (`me gu ##star ##ía ir … nasa`). Es ilustrativo; las etiquetas esperadas no cambian.
- La tabla de embeddings (119.547 × 768, 367 MB) está en `data/processed/mbert_word_embeddings.npy`. Con eso
  alcanza para RF y RNN (`nn.Embedding.from_pretrained(..., freeze=True)`), sin cargar `BertModel`.

## Decisiones pendientes

### Puntuación

- **Columnas separadas.** Como `punt_inicial` y `punt_final` son columnas distintas, `¿Qué?` **no** es un
  conflicto (lleva `¿` y `?`). Los conflictos reales quedan solo dentro de la puntuación final: `W.,`
  (abreviatura + coma, ej. `EE.UU.,`), `W?,`, `W?".`. Son muy pocos (≲ 0,05 % de las palabras). Hoy se
  resuelven con la prioridad `? > . > ,`; hay que confirmar esa regla.
- **Mapeo de signos fuera del esquema.** Propuesta actual: `!`, `…` y `...` → `.`; `¡`, `;`, `:`, comillas y
  paréntesis → nada. Falta decidir:
  - `:` es frecuente en GlobalVoices (9,4 cada 1000 palabras; 8,8 % de sus líneas terminan en `:`);
  - `;` cumple un rol parecido a la coma o al punto.
  - `¡…!` → `.` hace que las exclamaciones cuenten como oraciones normales.
- **Abreviaturas.** El `.` de la consigna es "división de oraciones", pero muchos `.` a mitad de línea son
  abreviaturas (`EE.UU.`, `Sr.`, `Dr.`). Después de un `.` interno, la palabra siguiente va con mayúscula solo
  en el 26 % de los casos en NewsCommentary y en el 35 % en GlobalVoices, contra el 96 % en `ln`. Opciones:
  - no etiquetar como `.` las abreviaturas conocidas;
  - etiquetarlas igual;
  - filtrar las líneas que las tengan.

### Palabras "raras" (a resolver más adelante)

- **Palabras partidas**: palabras donde algún token después del primero no empieza con `##`. Son entre el
  0,1 % y el 1,2 % de las palabras, según el corpus. Ejemplos:
  - números: `40.000`, `2.0`;
  - guiones: `estado-nación`, `6-3`;
  - abreviaturas: `ee.uu` → `ee . u ##u`;
  - apóstrofes: `mcdonald's` → `m ##c ##dona ##ld ' s`;
  - entidades HTML: `&#160;`.
- **Problema.** Desde los tokens solos no se puede saber dónde empieza cada palabra, y la evaluación es a
  nivel palabra. Si el evaluador agrupa por `##`, la puntuación final y la capitalización de estas palabras
  podrían caer en el token equivocado. **Preguntar a los docentes cómo agrupan tokens en palabras para
  evaluar.**
- Mientras tanto, conviene que el modelo aprenda a nivel token tal como lo pide la consigna: `?` en el último
  token, capitalización en todos.
- **Capitalización 2** (`McDonald's`, `iPhone`): la consigna sugiere un diccionario de formas vistas en
  entrenamiento. Falta definir qué hacer con las palabras no vistas.

### Datos y preprocesamiento

- **Instancias con varias oraciones.** La evaluación puede traer varias oraciones por instancia, pero casi
  todos los corpus vienen de a una oración por línea. Si se entrena con líneas sueltas, el `.` queda siempre
  al final y el modelo puede aprender la *posición* en vez del corte. Idea: armar las instancias de
  entrenamiento concatenando líneas consecutivas (el muestreo por bloques conserva el orden) y cortando
  ventanas de largo variable, también en medio de una oración.
- **Largo de secuencia.** La mediana es de 6 a 33 tokens por línea según el corpus, pero los párrafos de `ln`
  tienen p95 = 180 y máximo 462 → hay que truncar o partir en ventanas.
- **Embeddings "cased" con entrada en minúscula.** El modelo solo ve tokens en minúscula, y `presidente` y
  `Presidente` tienen vectores distintos. Hay palabras comunes que no son un token entero (`hola` →
  `hol ##a`), así que el embedding de una palabra puede depender mucho de sus subtokens. Para el RF (a.i) se
  usa el promedio de los tokens de la palabra.
- **Desbalance + F1 macro.** Las clases raras pesan igual que las comunes: `¿` 0,23 %, `?` 0,27 %,
  capitalización 2 0,14 %, capitalización 3 0,57 %. Opciones: pesos de clase en la pérdida, sobremuestreo de
  líneas con preguntas, umbrales por clase.
- **Fuentes por clase.** Las preguntas salen sobre todo de OpenSubtitles (~10× el resto) y de TED.
  Europarl, NewsCommentary y `ln` dan `,` y `.` limpios. all_wikis y GlobalVoices son los que más
  capitalización 2 y 3 tienen.
- **Filtros sugeridos** (detalle en las conclusiones del análisis exploratorio):
  - OpenSubtitles: quitar el guion de diálogo; filtrar las líneas con < 4 palabras (son el 40 %) y las que
    tienen distinta cantidad de `¿` y `?`.
  - GlobalVoices: títulos (el 18 % de las líneas no termina en `. ? !`).
  - TED: metadatos (URLs, tags, números de charla).
  - Europarl y NewsCommentary: entidades HTML → `html.unescape`. Europarl además tiene marcas de orador
    (`Verts/ALE. -`).
  - `ln`:
    - texto fijo cortado al final del ~83 % de los artículos ("Conforme a los criterios de");
    - encabezados de lotería y firmas de agencia;
    - mojibake cp1252 (caracteres de control C1 en lugar de `– ’ “ ” —`);
    - hay que separar los párrafos en oraciones.

## Modelos e infraestructura

- **Compartir pesos entre tareas** (pregunta del póster): comparar un modelo multitarea (un encoder y tres
  cabezas) contra tres modelos separados. El benchmark del notebook de pruebas ya usa la versión multitarea.
- **CPU local** (i5-1235U, 24 GB, sin GPU): LSTM de 128 ≈ 24–39 mil tokens/s entrenando; BiLSTM de 256 ≈
  6,5–8 mil. Una época con ~1 M de líneas tardaría entre ~20 min y ~1,5 h. Local sirve para depurar y para
  experimentos con subconjuntos; los entrenamientos completos, en Colab con GPU.
- **Entorno**: Python 3.14, torch 2.12 (CPU), transformers 5.22.

## Pendientes de mantenimiento

- `Trabajo Practico II/data/` no está en `.gitignore`: tiene ~15 GB de datos crudos y el `.npy` de 367 MB.
  Hay que excluirlo antes de commitear.
