"""Etiquetas por palabra: puntuación inicial, puntuación final y capitalización.

Mismas reglas que el notebook de análisis exploratorio (`analisis_distribucion_clases.ipynb`), en un solo lugar
para que el análisis, el armado de instancias y el entrenamiento usen exactamente lo mismo.

El texto limpio (nivel 1) conserva los signos originales; el mapeo de los signos fuera del esquema
(`!` -> `.`, `;` -> nada, ...) se aplica acá, al etiquetar. Los `...` dependen del contexto (ver `suspensivos`).

Puntos dentro de una palabra (ver docs/plan_datos.md, "Puntos dentro de las palabras"):
- entre dos letras separan palabras, y cada una lleva su signo: 'EE.UU.' -> 'ee' (.) 'uu' (.), 'cosa...que' -> 'cosa'
  (regla de los '...') 'que';
- entre dos dígitos pasan a coma en la entrada del modelo y no llevan etiqueta: '40.000' -> '40,000'.
"""
import re
from collections import Counter

CLASES_INI = ["vacío", "¿"]
CLASES_FIN = ["vacío", ",", ".", "?"]
CLASES_CAP = [0, 1, 2, 3]   # 0 minúscula · 1 inicial · 2 mixta (iPhone, McDonald's) · 3 todo mayúscula
SIGNOS_ESQUEMA = {"¿", ",", ".", "?"}
PRIORIDAD_FIN = ["?", ".", ","]   # si una palabra pide más de un cierre ('dijo?.'), gana el primero

# signo fuera del esquema -> signo del esquema ("" = se descarta)
MAPEO = {
    "!": ".", "…": ".", "...": ".",   # los '...' en realidad los decide `suspensivos` (contexto)
    "¡": "", ";": "", ":": "",
    '"': "", "'": "", "«": "", "»": "", "“": "", "”": "", "‘": "", "’": "", "„": "",
    "(": "", ")": "", "[": "", "]": "",
}

APERTURA = set("¿¡«“‘([{„")
_SIGNOS = re.compile(r"\.{2,}|[\W_]")
_PARTES = re.compile(r"^([\W_]*)(.*?)([\W_]*)$", re.S)
_PUNTO_ENTRE_LETRAS = re.compile(r"(?<=[^\W\d_])(\.+)(?=[^\W\d_])")   # 'EE.UU', 'a.m', 'cosa...que'
_PUNTO_ENTRE_DIGITOS = re.compile(r"(?<=\d)\.(?=\d)")                 # '40.000', '3.5'
_INVISIBLES = re.compile("[­​-‏⁠﻿]")       # guion blando, ancho cero (el tokenizador los ignora)


def signos(s):
    """Signos de un pedazo de texto, de a uno. Dos o más puntos seguidos cuentan como un solo '...' ('..' casi
    siempre son suspensivos mal tipeados)."""
    out = []
    for x in _SIGNOS.findall(s):
        if len(x) > 1:
            x = "..."
        if not x.isspace():
            out.append(x)
    return out


def capitalizacion(nucleo):
    letras = [c for c in nucleo if c.isalpha()]
    n_may = sum(c.isupper() for c in letras)
    if n_may == 0:
        return 0
    if n_may == len(letras):
        return 3 if len(letras) > 1 else 1
    if letras[0].isupper() and n_may == 1:
        return 1
    return 2


def segmentar(texto, pos_signos=None):
    """Parte el texto en palabras [prefijo, núcleo, sufijo]. Palabra = token separado por espacios con al menos un
    carácter alfanumérico. Los tokens sin alfanuméricos ('-', '...') se pegan al prefijo de la palabra siguiente si
    tienen un signo de apertura, y si no al sufijo de la anterior. Un punto entre dos letras parte el token en varias
    palabras ('EE.UU.' -> 'EE' + '.', 'UU' + '.'). `pos_signos` (Counter) cuenta (signo, posición)."""
    palabras, pendiente = [], []
    for t in texto.split():
        if any(c.isalnum() for c in t):
            pre_s, nucleo, suf_s = _PARTES.match(t).groups()
            partes = _PUNTO_ENTRE_LETRAS.split(nucleo)          # [palabra, puntos, palabra, puntos, ..., palabra]
            nucleos = partes[0::2]
            sufijos = [signos(p) for p in partes[1::2]] + [signos(suf_s)]
            pre = signos(pre_s)
            if pos_signos is not None:
                pos_signos.update((s, "inicio") for s in pre)
                pos_signos.update((s, "final") for suf in sufijos for s in suf)
                pos_signos.update((s, "medio") for n in nucleos for s in signos(n))
            for k, (n, suf) in enumerate(zip(nucleos, sufijos)):
                palabras.append([pendiente + pre if k == 0 else [], n, suf])
            pendiente = []
        else:
            ss = signos(t)
            if pos_signos is not None:
                pos_signos.update((s, "suelto") for s in ss)
            if palabras and not any(s in APERTURA for s in ss):
                palabras[-1][2].extend(ss)
            else:
                pendiente.extend(ss)
    if pendiente and palabras:
        palabras[-1][2].extend(pendiente)
    return palabras


# Palabras después de las cuales unos '...' seguidos de minúscula son una duda o un corte dentro de la frase
# ('una... cosa', 'la hija de... y'), no una pausa entre partes de la oración: ahí no va coma.
FUNCIONALES = set("""
el la los las lo un una unos unas al del de a en con por para sin sobre entre hasta desde hacia según tras
y e o u ni que pero sino si como cuando donde porque pues aunque mientras
mi mis tu tus su sus nuestro nuestra nuestros nuestras este esta estos estas ese esa esos esas aquel aquella
me te se le les nos os muy más menos tan
""".split())
SUSPENSIVOS = {"...", "…"}


def suspensivos(nucleo, siguiente):
    """Etiqueta de unos '...' (sin otro signo del esquema en la palabra), según lo que sigue:
    mayúscula o fin de oración -> '.'; minúscula -> ',' (pausa: 'si no mejora... entonces'), salvo después de una
    palabra funcional o si la siguiente repite la anterior ('una... cosa', 'tres... tres') -> vacío."""
    if siguiente is None or capitalizacion(siguiente) != 0:
        return "."
    if nucleo.lower() in FUNCIONALES or siguiente.lower() == nucleo.lower():
        return "vacío"
    return ","


def etiquetas_palabra(pre, suf, mapeo=MAPEO, nucleo="", siguiente=None):
    """(inicial, final) de una palabra. `mapeo=None` = etiquetas crudas (solo los signos del esquema tal cual).
    `nucleo` y `siguiente` (núcleo de la palabra que sigue, None si es la última) deciden los '...'."""
    if mapeo is not None:
        hay_susp = any(s in SUSPENSIVOS for s in suf)
        pre = [mapeo.get(s, s) for s in pre]
        suf = [mapeo.get(s, s) for s in suf if s not in SUSPENSIVOS]
    ini = "¿" if "¿" in pre else "vacío"
    fin = next((p for p in PRIORIDAD_FIN if p in suf), "vacío")
    if mapeo is not None and hay_susp and fin == "vacío":
        fin = suspensivos(nucleo, siguiente)
    return ini, fin


def etiquetar(texto, mapeo=MAPEO):
    """Lista de (palabra en minúscula y sin signos, inicial, final, capitalización): lo que ve el modelo y lo que
    tiene que predecir. El texto de entrada del test es ' '.join(p for p, *_ in etiquetar(texto)).
    En los números el punto interno pasa a coma ('40.000' -> '40,000'). Se sacan los caracteres invisibles de formato
    (guion blando 'lla\\xadnura' -> 'llanura')."""
    out, palabras = [], segmentar(_INVISIBLES.sub("", texto))
    for k, (pre, nucleo, suf) in enumerate(palabras):
        siguiente = palabras[k + 1][1] if k + 1 < len(palabras) else None
        ini, fin = etiquetas_palabra(pre, suf, mapeo, nucleo, siguiente)
        out.append((_PUNTO_ENTRE_DIGITOS.sub(",", nucleo.lower()), ini, fin, capitalizacion(nucleo)))
    return out


def reconstruir(etiquetado):
    """Inverso de `etiquetar`: el texto 'ideal' que el modelo debería producir (útil para ver el efecto del mapeo)."""
    partes = []
    for palabra, ini, fin, cap in etiquetado:
        w = palabra.upper() if cap == 3 else palabra[:1].upper() + palabra[1:] if cap == 1 else palabra
        partes.append(("¿" if ini == "¿" else "") + w + ("" if fin == "vacío" else fin))
    return " ".join(partes)


if __name__ == "__main__":
    assert [capitalizacion(w) for w in ["hola", "2026", "Hola", "A", "McDonald's", "iPhone", "ONU", "Ñandú", "ÑU"]] \
        == [0, 0, 1, 1, 2, 2, 3, 1, 3]
    assert reconstruir(etiquetar("- ¿Qué? dijo él... ¡Hola!")) == "¿Qué? dijo él. Hola."
    assert reconstruir(etiquetar("Sí; pero (no) «siempre»: ya.")) == "Sí pero no siempre ya."
    assert etiquetar("¿Vienes?", mapeo=None)[0][1:3] == ("¿", "?")
    assert reconstruir(etiquetar("Si no mejora... entonces lo internamos.")) == "Si no mejora, entonces lo internamos."
    assert reconstruir(etiquetar("Tuve que hacer una... cosa.")) == "Tuve que hacer una cosa."
    assert reconstruir(etiquetar("Tres... tres días... Y entonces...")) == "Tres tres días. Y entonces."
    assert reconstruir(etiquetar("¿Por papá...?")) == "¿Por papá?"
    # '..' = '...'
    assert reconstruir(etiquetar("Bueno.. ya veremos.. Chau..")) == "Bueno, ya veremos. Chau."
    # puntos entre letras: palabras separadas, cada una con su '.'; las abreviaturas llevan '.'
    assert etiquetar("de EE.UU. con")[1:3] == [("ee", "vacío", ".", 3), ("uu", "vacío", ".", 3)]
    assert reconstruir(etiquetar("El Sr. Pérez llegó a EE.UU, a las 8 a.m. y dijo: no.")) \
        == "El Sr. Pérez llegó a EE. UU, a las 8 a. m. y dijo no."
    assert reconstruir(etiquetar("Era una cosa...que no sé.")) == "Era una cosa, que no sé."
    # puntos entre dígitos: coma en la entrada, sin etiqueta
    assert etiquetar("Pagó 40.000 pesos, o 3.5 mil.")[1] == ("40,000", "vacío", "vacío", 0)
    assert etiquetar("Pagó 3.5.")[1] == ("3,5", "vacío", ".", 0)
    assert [p for p, *_ in etiquetar("Lo vi en McDonald's ayer.")] == ["lo", "vi", "en", "mcdonald's", "ayer"]
    assert etiquetar("La lla\xadnura, horri\xadble.")[1] == ("llanura", "vacío", ",", 0)
    print("ok")
