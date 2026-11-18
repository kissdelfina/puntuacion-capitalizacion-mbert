# Atributos a mano del modelo a.ii: 10 de forma de la palabra y n_tokens. Detalle en docs/plan_RF_aii.md
import numpy as np
import pandas as pd

VOCALES = "aeiouáéíóúü"
TILDES = "áéíóú"
# en español solo existen ll, rr, cc y nn: cualquier otra doble es palabra importada
DOBLES_EXTRANJERAS = ("ss", "pp", "tt", "ff", "mm", "kk", "gg", "bb", "dd", "vv", "zz", "hh", "jj", "ww", "yy")

COLUMNAS_FORMA = ["largo", "prop_vocales", "n_acentos", "pos_tilde", "racha_consonantes", "prop_letras_distintas",
                  "doble_consonante_extranjera", "termina_en_mente", "termina_en_cion", "termina_en_ez"]
COLUMNA_TOKENS = "n_tokens"
COLUMNAS = COLUMNAS_FORMA + [COLUMNA_TOKENS]


# aproximamos una sílaba por cada grupo de vocales
def _silabas(palabra):
    return [i for i, c in enumerate(palabra) if c in VOCALES and (i == 0 or palabra[i - 1] not in VOCALES)]


# 0 sin tilde, 1 aguda, 2 grave, 3 esdrújula o antes. Es la tilde escrita, que separa cómo de como (sirve para el ¿)
def pos_tilde(palabra):
    silabas = _silabas(palabra)
    tildes = [i for i, c in enumerate(palabra) if c in TILDES]
    if not tildes or not silabas:
        return 0
    return min(sum(1 for i in silabas if i > tildes[0]) + 1, 3)


def racha_consonantes(palabra):
    mayor = actual = 0
    for c in palabra:
        actual = actual + 1 if c.isalpha() and c not in VOCALES else 0
        mayor = max(mayor, actual)
    return mayor


# baja en siglas como ee, uu, iii
def prop_letras_distintas(palabra):
    return len(set(palabra)) / len(palabra) if palabra else 0.0


def atributos(palabras, n_tokens=None):
    p = pd.Series(palabras, dtype="string").fillna("").astype(str).reset_index(drop=True)
    largo = p.str.len()
    seguro = largo.clip(lower=1)

    X = pd.DataFrame({
        "largo": largo.astype(np.int16),
        "prop_vocales": (p.str.count(f"[{VOCALES}]") / seguro).astype(np.float32),
        "n_acentos": p.str.count(f"[{TILDES}ü]").astype(np.int16),
        "pos_tilde": p.map(pos_tilde).astype(np.int8),
        "racha_consonantes": p.map(racha_consonantes).astype(np.int16),
        "prop_letras_distintas": p.map(prop_letras_distintas).astype(np.float32),
        "doble_consonante_extranjera": p.str.contains("|".join(DOBLES_EXTRANJERAS), regex=True).astype(np.int8),
        "termina_en_mente": p.str.endswith("mente").astype(np.int8),
        # el morfema, no solo el singular: 'nación' y 'naciones' son lo mismo
        "termina_en_cion": (p.str.endswith("ción") | p.str.endswith("ciones")).astype(np.int8),
        "termina_en_ez": p.str.endswith("ez").astype(np.int8),
    })
    if n_tokens is not None:
        X[COLUMNA_TOKENS] = np.asarray(n_tokens, dtype=np.int16)
    return X
