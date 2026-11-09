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

Se usan los 7 corpus con OpenSubtitles como base (36,5 %), porque es el único con preguntas en abundancia: el 54 % de sus
ventanas tienen una afirmación, una pregunta y otra afirmación (A→Q→A), contra el 5 % del total. Sobran datos: no hace
falta usar ningún corpus entero salvo TED, que no alcanza para su 10 % (ver abajo). El presupuesto es de unos 25 M de palabras para entrenar.

| Corpus | Tamaño | Palabras aprox. | Palabras/línea (mediana) | Ventanas con alguna `?` | Ventanas A→Q→A | Para qué sirve | Peso en train |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OpenSubtitles | 6,8 GB | ~1.200 M (~600 M sin duplicados) | 4 | 68,6 % | 53,7 % | preguntas, `¿`, diálogo, frases cortas | 36,5 % |
| ln (noticias) | 404 MB | ~66 M | 46 | 9,1 % | 4,2 % | prosa larga y comas | 15 % |
| all_wikis | 3,7 GB | ~600 M | 21 | 1,3 % | 0,7 % | nombres propios, siglas (mayúsculas) | 15 % |
| TED | 15 MB | 2,5 M | 13 | 18,9 % | 8,6 % | oral, preguntas retóricas | 8,5 % (todo) |
| Europarl | 353 MB | ~58 M | 23 | 5,4 % | 1,0 % | registro formal | 10 % |
| GlobalVoices | 112 MB | ~18 M | 17 | 10,0 % | 3,2 % | noticias de varios países | 10 % |
| NewsCommentary | 47 MB | ~8 M | 24 | 5,4 % | 1,2 % | ensayo | 5 % |

Con estos pesos, el 30 % de las ventanas tienen alguna pregunta y el 22 % son A→Q→A. Las palabras de los corpus grandes
son estimaciones por tamaño; las columnas de ventanas y palabras por línea salen del notebook de análisis
(secciones 6 y 8, `resultados/analisis_distribucion_clases/`).

**TED no llega al 10 %.** Después de limpiar quedan 2,38 M de palabras; usándolo entero, el 90 % de train son ~2,1 M,
el ~8,6 % de 25 M. Se usa entero con un peso de 8,5 % y los 1,5 puntos que faltan van a OpenSubtitles, la otra fuente de
preguntas (35 % → 36,5 %).

Los pesos son un punto de partida. Si en el test hay pocas preguntas, se baja OpenSubtitles; si hay mucha prosa, se sube
ln. Para decidir hay que mirar la validación por corpus (ver División).

## Filtros de limpieza

Todos los filtros están en `scripts/filtros.py`. Probados sobre 200.000 líneas de OpenSubtitles, conservan el 97 %
(194.046 líneas) y unen 1.192 oraciones partidas (`notebooks/filtros_opensubtitles.ipynb`).

**Comunes a todos los corpus**

1. Normalizar: arreglar el mojibake con `ftfy` (solo en las líneas con caracteres sospechosos: controles C1 de cp1252
   como `\x85` = `…` y `\x91`–`\x94` = comillas, o restos de UTF-8 decodificado dos veces como `Ã³`), NFC y espacios
   colapsados. El `ftfy` va antes de colapsar espacios, porque `\x85` cuenta como espacio y se perderían los `…`.
2. Sacar los espacios de más antes de un signo de cierre y después de uno de apertura (`hola ,` → `hola,`).
3. Agregar los espacios que faltan (`hola,chau` → `hola, chau`). El punto solo se separa entre una minúscula y una
   mayúscula, para no romper `EE.UU.` ni `3.5`.
4. Completar el `¿` con la regla segura: se pone al principio de la oración solo si no hay `,`, `:` ni `;` antes del
   `?`; si hay, se descarta la línea. Acierta el ~97,5 %. Ninguna oración se corta después de abreviaturas (`Sra.`,
   `Dr.`) ni de iniciales.
5. Descartar líneas con distinta cantidad de `¿` y de preguntas, con más del 50 % de las palabras en mayúscula (se
   cuentan las de 2 letras o más, para no perder siglas sueltas como `El FBI.`) o sin letras.
6. Partir en oraciones (`partir_oraciones`): `?` y `!` siempre cortan; el `.` solo si le sigue un espacio y una
   mayúscula, un signo de apertura o un guion, o si es el final. Así no corta en `300.000`, `uds. que` ni `cosa... que`,
   ni después de abreviaturas (`Sra.`, `Dr.`, `etc.`, lista `ABREVIATURAS`) o de iniciales (`D.B. Cooper`). Las comillas
   o paréntesis que cierran justo después del signo quedan con la oración.
7. Descartar los documentos que quedan con menos de 10 palabras.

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

Además, en OpenSubtitles:

- Se sacan las marcas (`<i>`, `{\an8}`, `[RISAS]`), las acotaciones en mayúscula entre paréntesis (`(EN INGLÉS)`), las
  etiquetas de orador en mayúscula (`JUAN:`) y los errores de OCR (`Mon¡que` → `Monique`).
- Se descartan como canciones las líneas con `♪`, `♫` o `#`, o que empiezan o terminan con `*`; y como créditos las que
  mencionan subtítulos, traducción, sincronización o una URL, y los créditos entre corchetes (`[ TheSubFactory
  Presenta: ]`).
- Se unen las oraciones partidas entre subtítulos: si una línea no termina en `. ? !` (o termina en `...`) y la
  siguiente empieza en minúscula, se juntan; los `...` de la unión y los del principio de línea (`...y entonces`) se
  sacan.
- Orden: primero la limpieza de cada línea, después colapsar repetidas y unir partidas, y recién ahí completar el `¿`,
  el balance y las mayúsculas, sobre las oraciones ya unidas.
- **No** se filtran las líneas cortas (< 4 palabras, el 40 % de las líneas), aunque se había sugerido en el análisis
  exploratorio: como las ventanas juntan oraciones seguidas, las frases cortas aportan contexto de diálogo y no quedan
  como instancias sueltas.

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

**Específicos de all_wikis:** cada slot de 1 MB se empieza a leer en el primer límite de artículo (línea vacía) y se
leen 1500 líneas; el último artículo del slot se descarta porque queda cortado.

**Pendiente en Europarl:** las marcas de orador (`Verts/ALE. -`), detectadas en el análisis exploratorio, todavía no
tienen filtro.

## Documentos, duplicados y división

OpenSubtitles tiene muchas películas repetidas, así que hay que deduplicarlo por bloques **antes** de dividir. La
división en train/val/test (90/5/5) se hace por documento, nunca por ventana.

**Qué es un documento en cada corpus**

| Corpus | Documento | Cómo se detecta |
| --- | --- | --- |
| TED | una charla | cada charla empieza con su URL |
| ln | un artículo | una fila del CSV = un artículo; párrafos separados por ` \| ` |
| OpenSubtitles | un bloque de 1000 líneas al azar (de los que no son duplicados) | se corta además en cada línea de créditos |
| all_wikis | un artículo, de slots de 1 MB al azar | los artículos están separados por líneas vacías |
| Europarl, NewsCommentary, GlobalVoices | una sesión o un artículo | una línea sin signo de cierre (título) empieza uno nuevo |

Los documentos de más de 1000 líneas se parten en varios, que conservan el mismo `grupo` (así una charla o una sesión
no queda repartida entre train y test). En all_wikis se leen slots de 1 MB en orden aleatorio y en OpenSubtitles bloques
de 1000 líneas en orden aleatorio (entre los que pasan el filtro de duplicados), hasta llegar a las palabras objetivo; en el resto se recorre el archivo entero y cada documento entra con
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

Método: una **pasada previa** por el archivo entero, en orden y en streaming (`os_indice_bloques` en `limpiar.py`,
~2 s por millón de líneas medido con datos sintéticos: unos 6–7 min de CPU para los ~200 M de líneas, más la lectura de
6,8 GB). Después el muestreo elige bloques al azar solo entre los que sobrevivieron.

1. Cada línea se normaliza: minúsculas, solo letras y espacios. Se usan solo las de 25 caracteres o más, que son ~el
   42 % de las líneas.
2. Se calcula el hash de cada una (crc32) y se guarda solo 1 de cada 8, los de `hash % 8 == 0`. Esto coincide con la
   versión exacta en el 97,7 % de los bloques, y para el archivo entero son ~12 M de hashes.
3. Se recorre el archivo en orden por bloques de 1000 líneas: si más del 50 % de los hashes del bloque ya se vieron, el
   bloque se descarta entero; si no, se guarda y se suman sus hashes. Así se conserva siempre la primera versión de cada
   película, aunque la copia esté a millones de líneas.
4. El resultado (offset de cada bloque, huellas, cuántas ya vistas y si se conserva) queda en
   `data/processed/limpio/os_bloques.tsv`; si el archivo crudo no cambió, la próxima corrida lo reusa.

Hacerlo al recorrer la muestra (como en la v1 de los datos) no sirve: un bloque solo se compara con los bloques ya
sorteados, y dos versiones de una película casi nunca caen sorteadas en tramos que se superpongan.

Como control final, se sacan de val y test las ventanas cuyo texto normalizado esté también en train (hash exacto). Las
traducciones distintas de la misma película no se detectan, pero son parecidas, no iguales, así que la fuga es menor.

**División**

- Se usa 90/5/5 por `grupo`, con semilla fija. En la mayoría de los corpus el grupo es el documento. En OpenSubtitles es
  un tramo de 20 slots de 1 MB seguidos (`slot // 20`, ~20 MB ≈ 600 mil líneas, porque un slot tiene ~30 mil), para que
  las versiones cercanas de una misma película caigan del mismo lado (la mediana entre copias es de 11.600 líneas). Las
  copias lejanas ya las sacó la pasada de duplicados. Quedan ~300 grupos, ~15 para val y ~15 para test.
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
| `..` | igual que `...` (casi siempre son suspensivos mal tipeados) |
| `...` / `…` seguido de mayúscula o al final | `.` |
| `...` seguido de minúscula | `,` (pausa: `si no mejora... entonces`) |
| `...` seguido de minúscula, después de palabra funcional o repetición | nada (duda: `una... cosa`, `tres... tres`) |
| `¡ ; : « » " ( ) [ ]` | nada |

El `:` queda sin etiqueta por ahora; no hay problema en que aparezca en una frase, y como el texto limpio lo conserva,
cambiarlo después es tocar una línea de `MAPEO`.

**Puntos dentro de las palabras.** La entrada del modelo es cada palabra en minúscula y sin los signos de los bordes,
pero con los internos (como en el `mcdonald's` de la consigna):

- Entre dos letras, el punto separa palabras, y cada una lleva `.`: `EE.UU.` son dos palabras, `ee` y `uu`, cada una con
  `.` y capitalización 3. Lo mismo `a.m.`, `D.C.`, `Sr.Pérez` o `cosa...que` (acá rige la regla de los `...`).
- Las abreviaturas (`Sr.`, `Dr.`, `etc.`) llevan `.` igual que un fin de oración. No se usa la división en oraciones
  para distinguirlas, porque una frase puede cortarse y seguir, y esa división no es confiable.
- En los números, el punto pasa a coma en la entrada (`40.000` → `40,000`, `3.5` → `3,5`); no lleva etiqueta.

Todavía no está medido cuántas palabras afecta cada regla: se ve al regenerar los datos y volver a correr el notebook de
análisis. Un efecto menor: los dominios también se parten (`PRI.org` → `pri.` `org`).

Análisis de la distribución resultante: `notebooks/analisis_datos_limpios.ipynb`.

## Formato y archivos

Se guardan dos niveles. El texto limpio en JSONL permite regenerar las ventanas sin volver a limpiar. Las ventanas van
en Parquet, ya divididas y listas para cargar. `data/raw/` no se toca.

| Archivo | Formato | Contenido | Lo genera |
| --- | --- | --- | --- |
| `data/processed/limpio/{corpus}.jsonl` | JSONL, un documento por línea | `doc_id`, `corpus`, `grupo` (unidad de división), `oraciones` (lista ordenada) | `scripts/limpiar.py` |
| `data/processed/limpio/resumen_{corpus}.json` | JSON | documentos, oraciones, palabras, descartes por paso | `scripts/limpiar.py` |
| `data/processed/limpio/os_bloques.tsv` | TSV | bloques de OpenSubtitles: offset, huellas, ya vistas, conservado | `scripts/limpiar.py` (pasada previa) |
| `data/processed/limpio/ln_parrafos_repetidos.txt` | texto | párrafos de texto fijo de ln | `scripts/limpiar.py` |
| `data/processed/instancias/{train,val,test}.parquet` | Parquet | `id`, `corpus`, `doc_id`, `texto`, `patron`, `n_palabras`, `cortada` | `scripts/armar_instancias.py` |
| `data/processed/instancias/manifest.json` | JSON | semillas, pesos por corpus, conteos por patrón y corpus | `scripts/armar_instancias.py` |
| `data/processed/cache/` (opcional) | `.npy` | ids de tokens y etiquetas por ventana, para no tokenizar en cada época | el dataloader |
| `submission.csv` | CSV | predicciones en el formato de la cátedra | el script de predicción |

Todo `data/` va en `.gitignore`: se regenera con los scripts y las semillas del `manifest.json`.

## Pendientes

- [x] Escribir `scripts/limpiar.py` (filtros + deduplicación de OpenSubtitles + JSONL por documento)
- [x] Deduplicación de OpenSubtitles con pasada previa en orden y grupo `slot // 20` (en `limpiar.py`)
- [x] `ftfy` para el mojibake, `..` como `...`, puntos dentro de palabras (`EE.UU.`, números)
- [ ] Regenerar los datos limpios con los crudos (`python scripts/limpiar.py`): cambian OpenSubtitles (deduplicación y
  peso) y, por `ftfy`, ln y algo de los demás. Subirlos como release `datos-limpio-v2` y volver a correr
  `notebooks/analisis_datos_limpios.ipynb`
- [ ] Escribir `scripts/armar_instancias.py` (ventanas, patrones, muestreo estratificado, división por `grupo`, hash
  entre splits).
- [x] Filtros propios de ln y de prosa en general
- [ ] Etiquetas de orador en TED con mayúscula y minúscula (`Sasa Vicinic: Es un gran video`): hoy quedan
- [ ] Marcas de orador en Europarl (`Verts/ALE. -`)
- [ ] Pasar el notebook de TED a `scripts/filtros.py`
- [x] Agregar `data/` al `.gitignore`
- [ ] Revisar las "palabras raras" (pendiente desde antes)
- [ ] Ajustar los pesos por corpus con la validación por corpus
