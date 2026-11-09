"""Filtros de limpieza de los corpus.

Cada filtro de línea recibe un str y devuelve el str modificado, o `None` si la línea se descarta.
`aplicar(linea, pasos)` corre una lista de pasos y registra cuáles cambiaron la línea (para inspeccionar).
"""
import html
import re
import unicodedata

import ftfy  # pip install ftfy

# ---------------------------------------------------------------------------------------------
# Comunes a todos los corpus
# ---------------------------------------------------------------------------------------------
CIERRE = r",.;:?!)\]»"
APERTURA = r"¿¡(\[«"
LETRA = r"[^\W\d_]"
MAYUS = "A-ZÁÉÍÓÚÜÑ"

# Fin de oración: '?' o '!' siempre; '.' solo si le sigue espacio + mayúscula/apertura o el fin del texto
# (no corta en "300.000", "uds. que" ni "cosa... que").
# Tampoco corta después de abreviaturas ('Sra. Brandt', 'Dr. G') ni de iniciales ('D.B. Cooper').
ABREVIATURAS = ["Sr", "Sra", "Srta", "Sres", "Dr", "Dra", "Ud", "Uds", "Vd", "Vds", "Lic", "Ing", "Prof", "Gral",
                "Cap", "Tte", "Sgto", "St", "Sto", "Sta", "Mr", "Mrs", "Ms", "Jr", "Nro", "etc", "pág", "aprox"]
_NO_ABREV = "".join(rf"(?<!\b{a})" for a in ABREVIATURAS) + rf"(?<!\b[{MAYUS}])"
FIN_ORACION = re.compile(rf"[?!]+[.]*|{_NO_ABREV}\.+(?=\s+[{MAYUS}¿¡\"“«\-–—]|\s*$)")


# Mojibake: controles C1 que en realidad son cp1252 ('\x85' = '…', '\x93' '\x94' = comillas, '\x96' = '–') o UTF-8
# decodificado dos veces ('canciÃ³n', 'â€œ'). `ftfy` se corre solo en esas líneas (es lento) y antes de colapsar
# espacios: '\x85' cuenta como espacio y se perderían los '…'.
_MOJIBAKE = re.compile(r"[\x80-\x9f]|[ÃÂ][\x80-\xbf]|â€")


def normalizar(s):
    """Arregla el mojibake (ftfy), saca caracteres invisibles (guion blando, ancho cero), NFC y espacios colapsados."""
    if _MOJIBAKE.search(s):
        s = ftfy.fix_text(s, uncurl_quotes=False)
    s = re.sub("[­​-‏⁠﻿]", "", s)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def sacar_espacios(s):
    """Filtro 1: 'hola ,' -> 'hola,' y '¿ qué' -> '¿qué'."""
    s = re.sub(rf"(?<=\S)[ \t]+([{CIERRE}])", r"\1", s)
    return re.sub(rf"([{APERTURA}])[ \t]+(?=\S)", r"\1", s)


def agregar_espacios(s):
    """Filtro 2: 'hola,chau' -> 'hola, chau', 'día.Y' -> 'día. Y', 'Y¿qué' -> 'Y ¿qué'.
    El punto solo entre minúscula (2+ letras) y mayúscula, para no romper 'EE.UU.', 'd.C.' o '3.5'."""
    s = re.sub(rf"([,;:?!)\]»])(?={LETRA}|[¿¡«])", r"\1 ", s)
    s = re.sub(rf"(?<=[a-záéíóúüñ]{{2}})\.(?=[{MAYUS}])", ". ", s)
    return re.sub(rf"(?<={LETRA})([¿¡])", r" \1", s)


def preguntas(s):
    """(inicio, frase) de cada oración que termina en '?'."""
    out, inicio = [], 0
    for m in FIN_ORACION.finditer(s):
        if "?" in m.group():
            out.append((inicio, s[inicio:m.end()]))
        inicio = m.end()
    return out


_PRE = re.compile(r"[\s\-–—\"“'«]*")


def completar_apertura_segura(s):
    """Filtro 3 (versión segura): agrega el '¿' al principio de las preguntas que no lo tienen, solo si no hay
    ',', ':' ni ';' antes del '?'. Si hay (no se sabe dónde empieza la pregunta), descarta la línea.
    Acierto medido en OpenSubtitles: ~97,5 % en los casos que completa."""
    partes, ultimo = [], 0
    for inicio, frase in preguntas(s):
        if "¿" in frase:
            continue
        p = _PRE.match(frase).end()
        if re.search(r"[,:;]", frase[p:frase.rfind("?")]):
            return None
        partes += [s[ultimo:inicio + p], "¿"]
        ultimo = inicio + p
    return "".join(partes) + s[ultimo:] if partes else s


def balance_preguntas(s):
    """Descarta líneas donde no coinciden la cantidad de '¿' y de preguntas."""
    return s if s.count("¿") == len(preguntas(s)) else None


def mayusculas_ok(s, umbral=0.5):
    """Descarta líneas donde más de `umbral` de las palabras (de 2+ letras) están enteras en mayúscula
    (títulos, carteles, gritos). Se cuenta por palabra para no perder siglas sueltas ('El FBI.')."""
    palabras = [w for w in re.findall(LETRA + "+", s) if len(w) >= 2]
    if palabras and sum(w.isupper() for w in palabras) / len(palabras) > umbral:
        return None
    return s


def tiene_letras(s):
    return s if re.search(LETRA, s) else None


# ---------------------------------------------------------------------------------------------
# OpenSubtitles
# ---------------------------------------------------------------------------------------------
_CREDITOS = re.compile(r"(?i)subt[ií]tul|traducci[oó]n|traducido|sincroniza|resync|opensubtitles|"
                       r"www\.|https?://|\.com\b|\.es\b|\.org\b|\baddic7ed\b|\bsubs\b")
_MUSICA = re.compile(r"[♪♫#]|^\s*\*|\*\s*$")


def os_marcas(s):
    """Saca etiquetas HTML, estilos {\\an8} y descripciones de sonido entre corchetes ([RISAS]).
    Descarta canciones (♪, #, *...*) y créditos de subtitulado."""
    if _MUSICA.search(s) or _CREDITOS.search(s):
        return None
    if any(re.search(r"(?i)corregid|presenta|sync|subs?\b", c) for c in re.findall(r"\[([^\]]*)\]", s)):
        return None  # créditos entre corchetes ('[ TheSubFactory Presenta: ]')
    # etiquetas, estilos, sonidos [risas] y acotaciones en mayúscula '(EN INGLES)'
    s = re.sub(rf"<[^>]+>|\{{[^}}]*\}}|\[[^\]]*\]|\([{MAYUS} ]+\)", " ", s)
    return normalizar(s)


def os_guiones(s):
    """Saca los guiones de diálogo: '- ¿Qué? - Nada.' -> '¿Qué? Nada.'."""
    s = re.sub(r"^\s*[-–—\x96]+\s*", "", s)
    return re.sub(r"(?<=[.?!…\"”])\s+[-–—]+\s*(?=\S)", " ", s)


def os_orador(s):
    """Saca etiquetas en mayúscula al principio ('VIRGINIA: Hola' -> 'Hola'); si no queda nada, descarta."""
    s = re.sub(rf"^[{MAYUS}][{MAYUS} .]{{1,30}}:\s*", "", s)
    return s or None


_OCR_L_LISTA = {"Ia": "la", "Ias": "las", "Io": "lo", "Ios": "los", "Ie": "le", "Ies": "les", "EI": "El", "éI": "él",
                "AI": "Al"}
_OCR_L_LISTA_RE = re.compile(r"\b(?:" + "|".join(_OCR_L_LISTA) + r")\b")
_OCR_L_MINUSCULA = re.compile(r"\b[a-záéíóúüñ]+I[a-záéíóúüñI]*\b")   # 'eI', 'tráemeIo', 'eIIa'
_OCR_L_NOMBRE = re.compile(r"\b(?!Mc|Mac)[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]+I[a-záéíóúüñI]*\b")   # 'DumbIedore', 'CáIlate'
_OCR_L_DOBLE = re.compile(r"\bII(?=[a-záéíóúüñ]{2,}\b)")              # 'IIamar' -> 'llamar'


def os_ocr(s):
    """Errores de OCR de los subtítulos:
    - '¡' entre minúsculas es una 'i' ('Mon¡que' -> 'Monique', 'd¡str¡to' -> 'distrito');
    - 'l' leída como 'I' mayúscula: 'Ia', 'Io', 'Ios', 'Ie', 'EI', 'éI', 'AI' -> 'la', 'lo', 'los', 'le', 'El', 'él',
      'Al'; una 'I' en una palabra que empieza en minúscula ('eI', 'tráemeIo', 'eIIa' -> 'el', 'tráemelo', 'ella'); 'II'
      al principio de una palabra en minúscula ('IIamar' -> 'llamar'); una 'I' después de una minúscula en una palabra
      con mayúscula inicial ('DumbIedore', 'CáIlate' -> 'Dumbledore', 'Cállate'), salvo los apellidos 'Mc'/'Mac'
      ('McIntosh'). No se tocan las palabras que empiezan con 'I' y siguen en minúscula ('Incluso', 'Iré', 'Italia').
      En OpenSubtitles v3 son ~10.200 palabras (~370 por millón); quedan ~140 sospechosas."""
    s = re.sub(r"(?<=[a-záéíóúñ])¡(?=[a-záéíóúñ])", "i", s)
    s = _OCR_L_LISTA_RE.sub(lambda m: _OCR_L_LISTA[m.group()], s)
    s = _OCR_L_MINUSCULA.sub(lambda m: m.group().replace("I", "l"), s)
    s = _OCR_L_NOMBRE.sub(lambda m: m.group()[0] + m.group()[1:].replace("I", "l"), s)
    return _OCR_L_DOBLE.sub("ll", s)


def os_suspensivos_inicio(s):
    """'...y entonces' -> 'y entonces' (continuación de la línea anterior)."""
    return re.sub(r"^(\.\.\.|…)\s*", "", s)


# Paso 1: limpieza de cada línea (antes de unir las oraciones partidas)
PASOS_OS_LINEA = [
    ("normalizar", normalizar),
    ("marcas / canciones / créditos", os_marcas),
    ("guiones de diálogo", os_guiones),
    ("etiqueta de orador", os_orador),
    ("OCR ¡ -> i", os_ocr),
    ("sacar espacios", sacar_espacios),
    ("agregar espacios", agregar_espacios),
    ("sin letras", tiene_letras),
]
# Paso 2: después de unir (el '¿' se decide sobre la oración completa)
PASOS_OS_ORACION = [
    ("... al inicio", os_suspensivos_inicio),
    ("completar ¿ (segura)", completar_apertura_segura),
    ("¿ y ? desbalanceados", balance_preguntas),
    ("mayúsculas > 50 %", mayusculas_ok),
]


# ---------------------------------------------------------------------------------------------
# Corpus de prosa (TED, ln, Europarl, GlobalVoices, NewsCommentary, all_wikis)
# ---------------------------------------------------------------------------------------------
def sacar_entidades(s):
    """'&quot;' -> '"' (Europarl, NewsCommentary)."""
    return html.unescape(s) if "&" in s else s


def basura_inicio(s):
    """Signos de cierre sueltos al principio (') Señora Presidenta' -> 'Señora Presidenta')."""
    return re.sub(r"^[)\]»,.;:]+\s*", "", s)


def termina_en_cierre(s):
    """Descarta líneas que no terminan en . ? ! … (títulos, encabezados, listas 'Ejemplos:', líneas cortadas)."""
    return s if re.search(r"[.?!…][\"”»)']*$", s) else None


PASOS_PROSA = [
    ("normalizar", normalizar),
    ("entidades HTML", sacar_entidades),
    ("basura al inicio", basura_inicio),
    ("sacar espacios", sacar_espacios),
    ("agregar espacios", agregar_espacios),
    ("sin letras", tiene_letras),
    ("sin cierre (título)", termina_en_cierre),
    ("completar ¿ (segura)", completar_apertura_segura),
    ("¿ y ? desbalanceados", balance_preguntas),
    ("mayúsculas > 50 %", mayusculas_ok),
]

# ln (La Nación)
_LN_LUGAR = re.compile(rf"^[{MAYUS}]{{2,}}(?:[ ][{MAYUS}]{{2,}}){{0,3}}\s*(?:\([^)]{{1,30}}\))?"
                       rf"(?:\.?\s*[-–—\x96]+\s*|\.\s+(?=[{MAYUS}][a-záéíóúñ]))")
LN_TITULO_PLANTILLA = re.compile(r"(?i)quiniela|loter[ií]a|sorteo|hor[óo]scopo")


def ln_encabezado_lugar(s):
    """Saca el encabezado de lugar de las noticias: 'WASHINGTON (AP).- La primera...' -> 'La primera...'."""
    return _LN_LUGAR.sub("", s)


_CIERRA_CITA = re.compile(r"[\"”»)']*")


def partir_oraciones(s):
    """Parte una línea limpia en oraciones con FIN_ORACION. Las comillas o paréntesis que cierran justo después del
    signo quedan con la oración ('Dijo "hola."' es una sola). Lo que queda sin signo al final es la última oración."""
    out, inicio = [], 0
    for m in FIN_ORACION.finditer(s):
        if m.end() <= inicio:
            continue
        fin = _CIERRA_CITA.match(s, m.end()).end()
        out.append(s[inicio:fin].strip())
        inicio = fin
    resto = s[inicio:].strip()
    if resto:
        out.append(resto)
    return [o for o in out if o]


def aplicar(linea, pasos):
    """Corre los pasos en orden. Devuelve (resultado o None, pasos que la cambiaron, paso que la descartó)."""
    s, cambios = linea, []
    for nombre, f in pasos:
        nuevo = f(s)
        if nuevo is None:
            return None, cambios, nombre
        if nuevo != s:
            cambios.append(nombre)
        s = nuevo
    return s, cambios, None


def colapsar_repetidas(lineas):
    """Saca líneas idénticas consecutivas ('¡Fuera!' x5 -> una)."""
    out = []
    for l in lineas:
        if not out or l != out[-1]:
            out.append(l)
    return out


def unir_partidas(lineas):
    """Une oraciones partidas entre subtítulos: si una línea no termina en . ? ! (o termina en '...') y la
    siguiente empieza en minúscula (o con '...' + minúscula), se juntan.
    Devuelve (líneas, lista de uniones [(parte1, parte2, unida)])."""
    out, uniones = [], []
    for l in lineas:
        sigue = re.match(r"(?:\.\.\.|…)?\s*[a-záéíóúüñ]", l)
        if out and sigue and (not re.search(r"[.?!…\"”»)]$", out[-1]) or out[-1].endswith(("...", "…"))):
            a = out[-1]
            out[-1] = re.sub(r"(\.\.\.|…)$", "", a).rstrip() + " " + os_suspensivos_inicio(l)
            uniones.append((a, l, out[-1]))
        else:
            out.append(l)
    return out, uniones


def limpiar_bloque_os(lineas):
    """Pipeline completo de OpenSubtitles sobre un bloque de líneas consecutivas (en orden).

    1. limpia cada línea (PASOS_OS_LINEA);  2. colapsa repetidas y une oraciones partidas;
    3. decide '¿', balance y mayúsculas sobre las oraciones ya unidas (PASOS_OS_ORACION).
    Devuelve (líneas limpias, registro, uniones). El registro tiene una entrada por línea procesada:
    (etapa, original, resultado o None, pasos que la cambiaron, paso que la descartó)."""
    registro, limpias = [], []
    for l in lineas:
        r, cambios, descarte = aplicar(l, PASOS_OS_LINEA)
        registro.append(("línea", l, r, cambios, descarte))
        if r is not None:
            limpias.append(r)
    limpias, uniones = unir_partidas(colapsar_repetidas(limpias))
    finales = []
    for l in limpias:
        r, cambios, descarte = aplicar(l, PASOS_OS_ORACION)
        registro.append(("oración", l, r, cambios, descarte))
        if r is not None:
            finales.append(r)
    return finales, registro, uniones
