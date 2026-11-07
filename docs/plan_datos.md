# TP II — Plan de datos

## Objetivo

Entrenar con ventanas de texto de corrido de 20 a 60 palabras, sacadas de 7 corpus limpios, con mucha más presencia de
preguntas que el promedio de los corpus. En el test nos dan frases completas en minúscula y sin signos; el modelo tiene
que poner, para cada token de mBERT:

- **puntuación inicial:** nada o `¿`;
- **puntuación final:** nada, `,`, `.` o `?`;
- **capitalización:** 4 clases (minúscula, inicial, mixta, todo mayúscula).

Como el modelo es recurrente y empieza con h0 = 0 en cada ventana, no necesita frases aisladas: alcanza con texto de
corrido. Lo que importa es que las ventanas tengan contexto mezclado (afirmaciones y preguntas, antes y después).

## Corpus y proporciones

Se usan los 7 corpus con OpenSubtitles como base (35 %), porque es el único con preguntas en abundancia: el 54 % de sus
ventanas tienen una afirmación, una pregunta y otra afirmación (A→Q→A), contra el 5 % del total. Sobran datos: no hace
falta usar ningún corpus entero salvo TED. El presupuesto es de unos 25 M de palabras para entrenar.

| Corpus | Tamaño | Palabras aprox. | Palabras/línea (mediana) | Ventanas con alguna `?` | Ventanas A→Q→A | Para qué sirve | Peso en train |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OpenSubtitles | 6,8 GB | ~1.200 M (~600 M sin duplicados) | 4 | 68,6 % | 53,7 % | preguntas, `¿`, diálogo, frases cortas | 35 % |
| ln (noticias) | 404 MB | ~66 M | 46 | 9,1 % | 4,2 % | prosa larga y comas | 15 % |
| all_wikis | 3,7 GB | ~600 M | 21 | 1,3 % | 0,7 % | nombres propios, siglas (mayúsculas) | 15 % |
| TED | 15 MB | 2,5 M | 13 | 18,9 % | 8,6 % | oral, preguntas retóricas | 10 % (todo) |
| Europarl | 353 MB | ~58 M | 23 | 5,4 % | 1,0 % | registro formal | 10 % |
| GlobalVoices | 112 MB | ~18 M | 17 | 10,0 % | 3,2 % | noticias de varios países | 10 % |
| NewsCommentary | 47 MB | ~8 M | 24 | 5,4 % | 1,2 % | ensayo | 5 % |

Con estos pesos, el 29 % de las ventanas tienen alguna pregunta y el 21 % son A→Q→A. Las palabras de los corpus grandes
son estimaciones por tamaño; las columnas de ventanas y palabras por línea salen del notebook de análisis
(secciones 6 y 8, `resultados/analisis_distribucion_clases/`).

Los pesos son un punto de partida. Si en el test hay pocas preguntas, se baja OpenSubtitles; si hay mucha prosa, se sube
ln. Para decidir hay que mirar la validación por corpus (ver División).

## Filtros de limpieza

Todos los filtros están en `scripts/filtros.py`. Probados sobre 200.000 líneas de OpenSubtitles, conservan el 97 %
(194.046 líneas) y unen 1.192 oraciones partidas (`notebooks/filtros_opensubtitles.ipynb`).

**Comunes a todos los corpus**

1. Normalizar: NFC y espacios colapsados.
2. Sacar los espacios de más antes de un signo de cierre y después de uno de apertura (`hola ,` → `hola,`).
3. Agregar los espacios que faltan (`hola,chau` → `hola, chau`). El punto solo se separa entre una minúscula y una
   mayúscula, para no romper `EE.UU.` ni `3.5`.
4. Completar el `¿` con la regla segura: se pone al principio de la oración solo si no hay `,`, `:` ni `;` antes del
   `?`; si hay, se descarta la línea. Acierta el ~97,5 %. Ninguna oración se corta después de abreviaturas (`Sra.`,
   `Dr.`) ni de iniciales.
5. Descartar líneas con distinta cantidad de `¿` y de preguntas, con más del 50 % de las palabras en mayúscula o sin
   letras.

**Específicos de OpenSubtitles** (las tasas son porcentaje de líneas)

| Paso | Efecto | Líneas |
| --- | --- | --- |
| Guiones de diálogo | `- ¿Qué? - Nada.` → `¿Qué? Nada.` | 14,1 % modificadas |
| Completar `¿` | regla segura | 1,10 % modificadas |
| Líneas repetidas seguidas | se colapsan en una | 0,85 % descartadas |
| Coma antes del `?` | no se sabe dónde va el `¿` | 0,30 % descartadas |
| Mayúsculas > 50 % | carteles, títulos | 0,44 % descartadas |
| Sin letras | | 0,41 % descartadas |
| Créditos y canciones | `Subtitulado por…`, `♪` | 0,22 % descartadas |
| `¿` y `?` desbalanceados | preguntas cortadas | 0,10 % descartadas |

Además, en OpenSubtitles se sacan las marcas (`<i>`, `{\an8}`, `[RISAS]`), las etiquetas de orador (`JUAN:`) y los
errores de OCR (`Mon¡que` → `Monique`), y se unen las oraciones partidas entre subtítulos.

**Específicos de TED:** descartar las 4 líneas de metadatos después de cada URL (resumen, tags, número y título).

**Específicos de ln (La Nación):**

- Descartar los artículos de plantilla: título con quiniela, lotería, sorteo u horóscopo, o remates de hacienda con
  listas de consignatarios (3 o más párrafos con "y Cía."). Son ~4.100 de 113.433 artículos.
- Descartar los párrafos de texto fijo: un párrafo idéntico que aparece en 20 artículos o más ("Conforme a los criterios
  de" en el 88 % de los artículos, "Descargá la aplicación de LA NACION. Es rápida y liviana.", "Agencias AFP y AP",
  mails de columnistas). La lista queda en `data/processed/limpio/ln_parrafos_repetidos.txt` (130 párrafos).
- Sacar el encabezado de lugar al principio del párrafo (`WASHINGTON (AP).- La primera…` → `La primera…`) y los
  guiones de diálogo de las entrevistas (`-Sí.`).

**Prosa en general (todos menos OpenSubtitles):** sacar entidades HTML (`&quot;`, 1,8 % de las líneas de Europarl) y
signos de cierre sueltos al principio (`) Señora Presidenta`), y descartar las líneas que no terminan en `. ? ! …`
(títulos, encabezados, `Ejemplos:`). Después de partir en oraciones se descartan las que no tienen letras (`.`, `1.`).

## Documentos, duplicados y división

OpenSubtitles tiene muchas películas repetidas, así que hay que deduplicarlo por bloques **antes** de dividir. La
división en train/val/test (90/5/5) se hace por documento, nunca por ventana.

**Qué es un documento en cada corpus**

| Corpus | Documento | Cómo se detecta |
| --- | --- | --- |
| TED | una charla | cada charla empieza con su URL |
| ln | un artículo | una fila del CSV = un artículo; párrafos separados por ` \| ` |
| OpenSubtitles | un bloque de 1000 líneas de un slot de 1 MB al azar | se corta además en cada línea de créditos |
| all_wikis | un artículo, de slots de 1 MB al azar | los artículos están separados por líneas vacías |
| Europarl, NewsCommentary, GlobalVoices | una sesión o un artículo | una línea sin signo de cierre (título) empieza uno nuevo |

Los documentos de más de 1000 líneas se parten. En OpenSubtitles y all_wikis (los más grandes) se leen slots de 1 MB en
orden aleatorio hasta llegar a las palabras objetivo; en el resto se recorre el archivo entero y cada documento entra con
probabilidad fija, para que la muestra cubra todo el archivo.

OpenSubtitles no tiene separadores: en 3 M de líneas hay una sola línea vacía. Las películas están en orden y los
créditos de subtitulado aparecen cada ~1.500 líneas (mediana), así que un tramo casi nunca mezcla dos películas.

**Películas repetidas en OpenSubtitles**

La misma película aparece varias veces, como versiones distintas del mismo subtítulo. En las primeras 20 M de líneas, el
33 % de las líneas distintivas (las que tienen 25 letras o más) repiten una línea que ya apareció más de 3.000 líneas
antes. La distribución por bloque de 1000 líneas es bimodal: un bloque es copia casi entera o casi nada.

| Líneas del bloque ya vistas antes | % de los bloques |
| --- | --- |
| 0–5 % | 54,5 % |
| 5–20 % | 5,9 % |
| 20–50 % | 6,0 % |
| 50–80 % | 6,9 % |
| 80–100 % | 26,6 % |

Por eso un umbral del 50 % separa limpio: se descarta el 33,5 % de los bloques (entre un tercio y la mitad según el
tramo del archivo).

Casi siempre la copia está cerca (mediana: 11.600 líneas después), pero el 33 % está a más de 20.000 líneas y el 12 % a
más de 1 M. Por eso dividir por tramos contiguos no alcanza.

Método, en streaming y sin cargar el archivo:

1. Cada línea se normaliza: minúsculas y solo letras. Se usan solo las de 25 letras o más, que son el 42 % de las
   líneas.
2. Se calcula el hash de cada una (crc32) y se guarda solo 1 de cada 8, los de `hash % 8 == 0`. Esto coincide con la
   versión exacta en el 97,7 % de los bloques, y para el archivo entero son ~12 M de hashes.
3. Se recorre el archivo en orden por bloques de 1000 líneas: si más del 50 % de los hashes del bloque ya se vieron, el
   bloque se descarta entero; si no, se guarda y se suman sus hashes.

Como control final, se sacan de val y test las ventanas cuyo texto normalizado esté también en train (hash exacto). Las
traducciones distintas de la misma película no se detectan, pero son parecidas, no iguales, así que la fuga es menor.

**División**

- Se usa 90/5/5 por documento, con semilla fija. En OpenSubtitles se asignan tramos grandes de 20.000 líneas, para que
  las versiones cercanas de una misma película caigan del mismo lado.
- La validación se reporta **por corpus** y también mezclada con los mismos pesos que train.
- El test propio no se toca hasta el final; el test de la cátedra es aparte.

## Armado de instancias

Cada instancia es una ventana de oraciones consecutivas de un mismo documento, de 20 a 60 palabras (sorteado), con
h0 = 0 al principio.

- **Alineada a oraciones (80–90 %):** empieza y termina en un fin de oración, como las frases completas del test.
- **Cortada (10–20 %):** empieza o termina a mitad de oración, para que el modelo no asuma que siempre empieza con
  mayúscula.
- **Patrón:** cada ventana se etiqueta según el tipo de sus oraciones (A = afirmación, Q = pregunta): `A`, `Q`, `A→Q`,
  `Q→A` o `A→Q→A`. El sorteo se estratifica por patrón para que todos los corpus aporten preguntas con contexto antes y
  después, no solo OpenSubtitles.
- **Tamaño:** unos 25 M de palabras son ~620.000 ventanas de 40 palabras en promedio. Val y test llevan 5 % cada uno.
- **Contexto de OpenSubtitles:** en una ventana suelen hablar dos personas, pero eso es igual en el test de diálogo y no
  molesta, porque el modelo solo ve palabras.

Las etiquetas no se guardan: `scripts/etiquetas.py` (`etiquetar(texto)`) las calcula por palabra al cargar, y después
se pasan a los tokens de mBERT (con -100 en el padding). Así se puede cambiar el mapeo de signos fuera del esquema sin
regenerar los datos. El mapeo actual:

| Signo | Etiqueta |
| --- | --- |
| `!` | `.` |
| `...` / `…` seguido de mayúscula o al final | `.` |
| `...` seguido de minúscula | `,` (pausa: `si no mejora... entonces`) |
| `...` seguido de minúscula, después de palabra funcional o repetición | nada (duda: `una... cosa`, `tres... tres`) |
| `¡ ; : « » " ( ) [ ]` | nada |

Análisis de la distribución resultante: `notebooks/analisis_datos_limpios.ipynb`.

## Formato y archivos

Se guardan dos niveles. El texto limpio en JSONL permite regenerar las ventanas sin volver a limpiar. Las ventanas van
en Parquet, ya divididas y listas para cargar. `data/raw/` no se toca.

| Archivo | Formato | Contenido | Lo genera |
| --- | --- | --- | --- |
| `data/processed/limpio/{corpus}.jsonl` | JSONL, un documento por línea | `doc_id`, `corpus`, `grupo` (unidad de división), `oraciones` (lista ordenada) | `scripts/limpiar.py` |
| `data/processed/limpio/resumen_{corpus}.json` | JSON | documentos, oraciones, palabras, descartes por paso | `scripts/limpiar.py` |
| `data/processed/limpio/os_bloques_descartados.txt` | texto | slots de OpenSubtitles descartados por duplicados | `scripts/limpiar.py` |
| `data/processed/limpio/ln_parrafos_repetidos.txt` | texto | párrafos de texto fijo de ln | `scripts/limpiar.py` |
| `data/processed/instancias/{train,val,test}.parquet` | Parquet | `id`, `corpus`, `doc_id`, `texto`, `patron`, `n_palabras`, `cortada` | `scripts/armar_instancias.py` |
| `data/processed/instancias/manifest.json` | JSON | semillas, pesos por corpus, conteos por patrón y corpus | `scripts/armar_instancias.py` |
| `data/processed/cache/` (opcional) | `.npy` | ids de tokens y etiquetas por ventana, para no tokenizar en cada época | el dataloader |
| `submission.csv` | CSV | predicciones en el formato de la cátedra | el script de predicción |

Todo `data/` va en `.gitignore`: se regenera con los scripts y las semillas del `manifest.json`.

## Pendientes

- [x] Escribir `scripts/limpiar.py` (filtros + deduplicación de OpenSubtitles + JSONL por documento)
- [ ] Escribir `scripts/armar_instancias.py` (ventanas, patrones, muestreo estratificado, división, hash entre splits).
  En OpenSubtitles agrupar slots vecinos (p. ej. `slot // 20`) para la división: las versiones de una película suelen
  estar a menos de 20.000 líneas.
- [x] Filtros propios de ln y de prosa en general
- [ ] Etiquetas de orador en TED con mayúscula y minúscula (`Sasa Vicinic: Es un gran video`): hoy quedan
- [ ] Pasar el notebook de TED a `scripts/filtros.py`
- [x] Agregar `data/` al `.gitignore`
- [ ] Revisar las "palabras raras" (pendiente desde antes)
- [ ] Ajustar los pesos por corpus con la validación por corpus
