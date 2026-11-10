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

Se usan los 7 corpus con OpenSubtitles como base (38,3 %), porque es el único con preguntas en abundancia: el 54 % de sus
ventanas tienen una afirmación, una pregunta y otra afirmación (A→Q→A), contra el 5 % del total. Sobran datos: no hace
falta usar ningún corpus entero salvo TED, que no alcanza para su 10 % (ver abajo). El presupuesto es de unos 25 M de palabras para entrenar.

| Corpus | Tamaño | Palabras aprox. | Palabras/línea (mediana) | Ventanas con alguna `?` | Ventanas A→Q→A | Para qué sirve | Peso en train |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OpenSubtitles | 6,8 GB | ~1.200 M (~600 M sin duplicados) | 4 | 68,6 % | 53,7 % | preguntas, `¿`, diálogo, frases cortas | 38,3 % |
| ln (noticias) | 404 MB | ~66 M | 46 | 9,1 % | 4,2 % | prosa larga y comas | 15 % |
| all_wikis | 3,7 GB | ~600 M | 21 | 1,3 % | 0,7 % | nombres propios, siglas (mayúsculas) | 15 % |
| TED | 15 MB | 2,5 M | 13 | 18,9 % | 8,6 % | oral, preguntas retóricas | 6,7 % (todo) |
| Europarl | 353 MB | ~58 M | 23 | 5,4 % | 1,0 % | registro formal | 10 % |
| GlobalVoices | 112 MB | ~18 M | 17 | 10,0 % | 3,2 % | noticias de varios países | 10 % |
| NewsCommentary | 47 MB | ~8 M | 24 | 5,4 % | 1,2 % | ensayo | 5 % |

Con estos pesos (y antes de estratificar), el 31 % de las ventanas tienen alguna pregunta y el 22 % son A→Q→A. Las palabras de los corpus grandes
son estimaciones por tamaño; las columnas de ventanas y palabras por línea salen del notebook de análisis
(secciones 6 y 8, `resultados/analisis_distribucion_clases/`).

**TED no llega al 10 %.** Después de limpiar quedan 2,38 M de palabras; usándolo entero, el 70 % de train son ~1,67 M,
el ~6,7 % de 25 M. Se usa entero con un peso de 6,7 % y los 3,3 puntos que faltan van a OpenSubtitles, la otra fuente de
preguntas (35 % → 38,3 %).

**Lo que quedó después de limpiar** (división 70/15/15, `resumen_{corpus}.json`). Se limpia el doble de lo necesario
(`POOL = 2`), así que el objetivo es `peso × 25 M / 0,7 × 2`; train usa la mitad del 70 % de cada corpus, salvo TED, que
se usa entero.

| Corpus | Documentos | Oraciones | Palabras | Palabras/documento | % del objetivo | Documentos tomados del corpus |
| --- | --- | --- | --- | --- | --- | --- |
| OpenSubtitles | 7.563 | 4.963.084 | 27,36 M | 3.617 | 100 % | bloques al azar entre los conservados |
| ln | 18.909 | 459.292 | 10,46 M | 553 | 98 % | 17,7 % |
| all_wikis | 26.993 | 450.611 | 10,71 M | 397 | 100 % | slots al azar |
| TED | 1.146 | 165.327 | 2,38 M | 2.074 | 50 % (todo) | 100 % |
| Europarl | 3.577 | 276.968 | 7,16 M | 2.001 | 100 % | 14 % |
| GlobalVoices | 54.496 | 317.103 | 6,83 M | 125 | 96 % | 44 % |
| NewsCommentary | 3.834 | 136.230 | 3,57 M | 932 | 100 % | 52,5 % |
| **Total** | **116.518** | **6.768.615** | **68,46 M** | | | |

Un documento de OpenSubtitles es un tramo de hasta 1000 líneas, no una película entera (ver Documentos). GlobalVoices
y ln quedan un poco cortos porque la probabilidad de tomar cada documento se calcula con una estimación de palabras y
los filtros descartan algo más de lo previsto; no es falta de datos.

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
  etiquetas de orador en mayúscula (`JUAN:`) y los errores de OCR: `¡` por `i` (`Mon¡que` → `Monique`) y `I` mayúscula
  por `l` (`Ia` → `la`, `eI` → `el`, `EI` → `El`, `AI` → `Al`, `eIIa` → `ella`, `DumbIedore` → `Dumbledore`; no se tocan
  las palabras que empiezan con `I` como `Incluso` o `Italia`, ni los apellidos `Mc`/`Mac`). Desde la v4.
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
división en train/val/test (70/15/15) se hace por `grupo` (documento o tramo), nunca por ventana.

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

- Se usa **70/15/15 por `grupo`**: `crc32(grupo) % 100` → 0–69 train, 70–84 val, 85–99 test. No depende del orden ni
  de una semilla, así que al regenerar cada grupo cae en el mismo split. Se divide **antes** de armar ventanas.
- Un grupo es lo que no se puede repartir entre splits porque se parece demasiado entre sí: una charla (TED), un
  artículo (ln), una sesión o artículo entre títulos (Europarl, GlobalVoices, NewsCommentary; las partes de un documento
  largo conservan el grupo), un slot de 1 MB (all_wikis) o un tramo de 20 slots seguidos en OpenSubtitles (`slot // 20`,
  ~20 MB ≈ 650 mil líneas, porque un slot tiene ~33 mil), para que las versiones cercanas de una misma película caigan
  del mismo lado (la mediana entre copias es de 11.600 líneas). Las copias lejanas ya las sacó la pasada de duplicados.
  OpenSubtitles tiene ~325 grupos: ~49 para val y ~49 para test.
- ¿Por qué 70/15/15 y no 90/5/5? Es más estándar y, sobre todo, deja val y test con suficientes preguntas por corpus: con
  5 %, all_wikis tendría ~65 `?` en val y OpenSubtitles ~16 tramos; con 15 %, ~200 y ~49. Train sigue con 25 M de
  palabras y el pool de `limpiar.py` (`FRACCION_TRAIN = 0.7`) conserva el margen de 2× para estratificar; lo único que se
  pierde es TED en train (8,6 % → 6,7 %).
- La validación se reporta **por corpus**, mezclada, y sobre el subconjunto de ventanas con pregunta (ver Armado de
  instancias). Cada resultado por corpus muestra cuántas preguntas hubo.
- El test propio no se toca hasta el final; el test de la cátedra es aparte.

## Armado de instancias

Cada instancia es una ventana de texto corrido de un mismo documento, de 20 a 60 palabras (sorteado), con h0 = 0 al
principio (`scripts/armar_instancias.py`). Por qué dentro de cada documento: el contexto es real (una pregunta y su
respuesta, el mismo tema), hay varias oraciones por ventana (así el `.` no está siempre al final y el modelo no aprende
la posición) y ninguna ventana mezcla grupos de splits distintos.

- **Bordes móviles, sin perder palabras:** las ventanas se cortan una tras otra sobre el texto corrido del documento,
  sin solaparse. El borde cae en un fin de oración, salvo en el 8 % de los bordes (sorteado), que caen a mitad de
  oración: lo que queda de esa oración pasa entero a la ventana siguiente. Así ninguna palabra se pierde ni cambia de
  etiqueta; solo cambia en qué ventana cae. Un borde cortado deja dos ventanas cortadas, así que ~15 % de las ventanas
  empieza o termina a mitad de oración, como puede pasar en el test (y el modelo no aprende que la primera palabra
  siempre va con mayúscula). Si no hay un fin de oración entre 20 y 60 palabras (oraciones largas), el borde también
  cae a mitad de oración: en la v2, entre 13 % (OpenSubtitles) y 27 % (Europarl) de ventanas cortadas.
- **El final:** si al final del documento quedan menos de 20 palabras, se descartan.
- **Un corte en medio de una pregunta** puede dejar el `¿` en una ventana y el `?` en la otra: es correcto, el test puede
  traer exactamente eso.
- **Patrón:** cada ventana se etiqueta según el tipo de sus oraciones (A = afirmación, Q = pregunta): `A`, `Q`, `A→Q`,
  `Q→A`, `A→Q→A` u `otro`, y con `tiene_pregunta`.
- **Duplicados:** hash de la entrada normalizada; se sacan de val y test las ventanas que están en train, y los
  duplicados exactos dentro de cada split.
- **Train, estratificado ("primero las preguntas"):** en cada corpus la cuota es peso × 25 M de palabras. Primero entran
  todas las ventanas con pregunta, hasta el 50 % de la cuota, y el resto se completa al azar con ventanas sin pregunta.
  Como el pool es el doble de la cuota, cada corpus llega como mucho al doble de su proporción natural sin repetir texto
  (ln ~9 % → ~18 %, TED ~19 % → ~38 %, all_wikis ~1,3 % → ~2,6 %); OpenSubtitles ya supera el 50 % y queda como está.
  Así todos los corpus aportan preguntas con contexto antes y después, no solo OpenSubtitles.
- **Val y test, distribución natural:** usan todo su pedazo del pool, sin estratificar, para medir sobre texto real y
  poder calibrar umbrales (un train con preguntas de más tiende a predecir `?` de más). La "val con preguntas" es un
  filtro por `tiene_pregunta`, no un archivo aparte.
- **Control:** el `manifest.json` cuenta `¿` y `?` por corpus y split, y `armar_instancias.py` avisa si algún corpus
  queda con menos de 100 preguntas en val o en test.
- **Tamaño:** unos 25 M de palabras son ~620.000 ventanas de 40 palabras en promedio. Val y test, ~10 M de palabras cada
  uno (todo su pool).
- **Contexto de OpenSubtitles:** en una ventana suelen hablar dos personas, pero eso es igual en el test de diálogo y no
  molesta, porque el modelo solo ve palabras.

Las ventanas (nivel 2) guardan el texto **original**, no las etiquetas. `scripts/tokenizar.py` genera el nivel 3: para
cada ventana, `etiquetar(texto)` da las palabras en minúscula y sin signos con sus etiquetas; cada palabra se tokeniza
con mBERT y las etiquetas pasan a los tokens (`¿` al primero, el signo final al último, la capitalización a todos; -100
en el padding al entrenar). Si cambia el mapeo de signos, se vuelve a correr solo ese paso: la división y las ventanas no
cambian. El mapeo actual:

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

**Signos dentro de las palabras.** La entrada del modelo es cada palabra en minúscula y sin los signos de los bordes,
pero con los internos (como en el `mcdonald's` de la consigna):

- Entre dos letras, el punto separa palabras, y cada una lleva `.`: `EE.UU.` son dos palabras, `ee` y `uu`, cada una con
  `.` y capitalización 3. Lo mismo `a.m.`, `D.C.`, `Sr.Pérez` o `cosa...que` (acá rige la regla de los `...`).
- Más general (desde la v4): cualquier racha de signos entre dos letras que tenga al menos un signo de puntuación
  (`. , ; : ? ! ¿ ¡ …`) separa palabras. Lo que cierra queda en la anterior y, desde el primer signo de apertura
  (`¿ ¡ ( « “`), pasa a la siguiente: `tarea.-Sí` → `tarea` (`.`) `sí`; `msnm).En` → `msnm` (`.`) `en`;
  `Dijo:¿vienes?Sí.` → `dijo` `¿vienes?` `sí.`; `uno,dos` → `uno` (`,`) `dos`. Las comillas rectas `"` no se toman
  como apertura (no se sabe si abren o cierran; igual se descartan). Guiones, apóstrofos y barras solos no cortan
  (`coca-cola`, `o'neill`, `y/o`), ni los signos entre dígitos o entre letra y dígito (`7:00`, `6.º`). Afecta a
  3–120 palabras por millón según el corpus (antes quedaban palabras como `tarea.-sí` con signos adentro); las URL
  también se parten (`http://www` → `http` `www`).
- Las abreviaturas (`Sr.`, `Dr.`, `etc.`) llevan `.` igual que un fin de oración. No se usa la división en oraciones
  para distinguirlas, porque una frase puede cortarse y seguir, y esa división no es confiable.
- En los números, el punto pasa a coma en la entrada (`40.000` → `40,000`, `3.5` → `3,5`); no lleva etiqueta.

Todavía no está medido cuántas palabras afecta cada regla: se ve al regenerar los datos y volver a correr el notebook de
análisis. Un efecto menor: los dominios también se parten (`PRI.org` → `pri.` `org`).

Análisis de la distribución resultante: `notebooks/analisis_datos_limpios.ipynb`.

## Embeddings

`data/processed/mbert_word_embeddings.npy` (119.547 × 768, float32, 367 MB) es la tabla estática que pide la consigna
(`model.embeddings.word_embeddings.weight`): fila = `token_id`. La genera `scripts/extraer_embeddings.py`, que lee solo
ese tensor del archivo de pesos (sin `torch`, ~20 s). Se usa **congelada**: la consigna quiere que el contexto lo arme la
RNN, la tabla tiene ~92 M de parámetros (200 veces una LSTM de 128) y train usa solo el 27 % de sus filas (los tokens en
minúscula). Los tokens de val que no aparecen en train son el 0,024 % de val.

## Dataset del RF (modelos a.i y a.ii)

El RF necesita una tabla fija en memoria (una fila por palabra), no secuencias: con 768 números por palabra, las 25 M de
palabras de train serían ~77 GB. `scripts/armar_rf.py` saca una muestra de las mismas ventanas (mismos splits), sin
vecinos (cada palabra es un ejemplo independiente; los vecinos quedan para más adelante):

- **Train: 500 mil palabras "más o menos balanceadas".** Cada palabra va al grupo de su clase más rara (cap 2 < cap 3 <
  `¿` < `?` < `,` < `.` < cap 1 < ninguna) y se toma la misma cantidad de cada grupo (~67 mil); cap 2 no alcanza
  (29 mil) y entra entera. Resultado: `¿` 13,5 %; `,` 16,9 %, `.` 17,4 %, `?` 15,7 %; cap 1 33 %, cap 2 5,9 %, cap 3
  13,5 %. Un modelo entrenado así predice las clases raras de más: mirarlo en val y, si hace falta, ajustar umbrales.
- **Val y test: 1 de cada 50 palabras al azar** (distribución natural): 203 mil y 211 mil. El test no se mira hasta el
  final.
- Archivos en `data/processed/rf/`: `{split}_X_emb.npy` (float32, N × 768, promedio de los embeddings de los tokens de
  la palabra), `{split}_y.npy` (int8, N × 3: `ini`, `fin`, `cap`, mismas codificaciones que la RNN) y
  `{split}_palabras.parquet` (qué palabra es cada fila: ventana, posición, palabra, corpus, grupo), para mirar errores y
  calcular los atributos a mano (a.ii) sobre las mismas palabras. Las filas están mezcladas.
- Control: 0 errores en 9.000 filas recalculadas desde el texto original (palabra, promedio y etiquetas).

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
| `data/processed/tokens/{train,val,test}.parquet` | Parquet | por ventana: `token_ids`, `palabra_idx`, `ini`, `fin`, `cap` (listas) | `scripts/tokenizar.py` |
| `data/processed/tokens/{val,test}.csv` | CSV | mismas instancias en el formato de la cátedra, para probar la evaluación | `scripts/tokenizar.py` |
| `data/processed/mbert_word_embeddings.npy` | NumPy | tabla de embeddings estáticos (119.547 × 768) | `scripts/extraer_embeddings.py` |
| `data/processed/rf/{split}_X_emb.npy`, `{split}_y.npy`, `{split}_palabras.parquet` | NumPy / Parquet | dataset del RF, una fila por palabra | `scripts/armar_rf.py` |
| `submission.csv` | CSV | predicciones en el formato de la cátedra | el script de predicción |

Todo `data/` va en `.gitignore`: se regenera con los scripts y las semillas del `manifest.json`.

## Pendientes

- [x] Escribir `scripts/limpiar.py` (filtros + deduplicación de OpenSubtitles + JSONL por documento)
- [x] Deduplicación de OpenSubtitles con pasada previa en orden y grupo `slot // 20` (en `limpiar.py`)
- [x] `ftfy` para el mojibake, `..` como `...`, puntos dentro de palabras (`EE.UU.`, números)
- [x] Regenerar los datos limpios con los crudos (`python scripts/limpiar.py`), subirlos como release
  `datos-limpio-v2` y volver a correr `notebooks/analisis_datos_limpios.ipynb`
- [x] Regenerar los datos limpios con `FRACCION_TRAIN = 0.7` (70/15/15) y subirlos como `datos-limpio-v3`
- [x] Escribir `scripts/armar_instancias.py` (ventanas, patrones, muestreo estratificado, división por `grupo`, hash
  entre splits) y `scripts/tokenizar.py` (nivel 3: tokens de mBERT con sus etiquetas). Probados con la v2 al 5 %.
- [x] Correr los dos sobre la v3 completa y publicar el resultado como release `instancias-v1`. Train: 629 mil
  ventanas (25,0 M palabras, 33,4 M tokens, 30 % con pregunta); val: 257 mil (10,2 M); test: 267 mil (10,6 M).
  Control: 0 errores en ~834 mil palabras revisadas (tokens rearman la palabra y las etiquetas coinciden).
- [x] Filtros propios de ln y de prosa en general
- [ ] Etiquetas de orador en TED con mayúscula y minúscula (`Sasa Vicinic: Es un gran video`): hoy quedan
- [ ] Marcas de orador en Europarl (`Verts/ALE. -`)
- [ ] Pasar el notebook de TED a `scripts/filtros.py`
- [x] Agregar `data/` al `.gitignore`
- [ ] Revisar las "palabras raras" (pendiente desde antes)
- [ ] Ajustar los pesos por corpus con la validación por corpus
- [x] Filtro de OCR de OpenSubtitles: `l` leída como `I` (`Ia`, `Io`, `Ios`, `eI`, `EI`, `éI`, `AI`, `eIIa`,
  `DumbIedore`). Ensuciaba sobre todo cap 2 (`eI` ≈ 1–2 % de sus ejemplos) y cap 3 (`EI`). `os_ocr` ya lo corrige:
  medido sobre la v3, cambia 8.333 de 4,96 M oraciones y las palabras sospechosas bajan de 10.088 a 143 (casi todas
  apellidos reales: `McIntyre`, `McIntosh`)
- [x] Regenerar con el filtro de OCR (v4): limpieza, ventanas, tokens y RF, con el corte general de signos dentro de
  las palabras (`tarea.-Sí`). Releases `datos-limpio-v4` e `instancias-v2`. Palabras sospechosas de OCR en
  OpenSubtitles: 9.325 → 1; palabras de la entrada con signos entre letras: 0. Train: 629.202 ventanas (24,96 M
  palabras, 33,4 M tokens); val 256.541; test 266.537. Los otros corpus cambian entre 2 y 725 oraciones (caracteres
  invisibles). Control: en 40 mil ventanas, la entrada coincide con `etiquetar(texto)`; el ejemplo de la consigna da
  su CSV
- [ ] Atributos a mano del RF (a.ii) y, más adelante, atributos de las palabras vecinas
- [ ] Lector del CSV de test de la cátedra (palabras por `##`) y escritor del CSV de predicciones
