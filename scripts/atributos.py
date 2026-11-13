"""Atributos a mano del modelo a.ii: la palabra -> 11 números. Única fuente, para el notebook y para el CSV final.

    python scripts/atributos.py    # pruebas

La entrada es la palabra tal como viene en `data/processed/rf/{split}_palabras.parquet`: minúscula y sin puntuación
externa, pero conserva apóstrofos, guiones y la coma interna de los números (`mcdonald's`, `40,000`). Las palabras no
se limpian: si el test de la cátedra trae artefactos parecidos, conviene que el modelo los haya visto.

Ningún atributo puede mirar mayúsculas ni puntuación final (son las etiquetas), ni los vecinos, ni la posición en la
ventana, ni el corpus. Diez salen de la forma de la palabra; el único que no es `n_tokens`, que viene de la
tokenización de mBERT. El grupo confirmó el 2026-11-13 que vale usarlo: sale del tokenizador, no de la tabla de
embeddings, y el CSV de evaluación ya viene tokenizado. Sigue siendo opcional en la firma porque la diferencia
entre las corridas A1 y A2 es la ablación que mide cuánto aporta.

Los números de cada atributo (qué tan bien separa cada clase, medido sobre train) están en `docs/plan_RF_aii.md`.
"""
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


def _silabas(palabra):
    """Posición de la primera vocal de cada sílaba, aproximando una sílaba por grupo de vocales."""
    return [i for i, c in enumerate(palabra) if c in VOCALES and (i == 0 or palabra[i - 1] not in VOCALES)]


def pos_tilde(palabra):
    """Dónde cae la tilde ESCRITA: 0 ninguna · 1 aguda (última sílaba) · 2 grave · 3 esdrújula o antes.

    Es la tilde, no el acento prosódico: en español la tilde distingue además la función de la palabra
    (`cómo` interrogativo contra `como` comparativo), y eso es justo lo que sirve para predecir '¿'.
    """
    silabas = _silabas(palabra)
    tildes = [i for i, c in enumerate(palabra) if c in TILDES]
    if not tildes or not silabas:
        return 0
    return min(sum(1 for i in silabas if i > tildes[0]) + 1, 3)


def racha_consonantes(palabra):
    """Racha más larga de letras consonantes seguidas. Los dígitos y los signos cortan la racha."""
    mayor = actual = 0
    for c in palabra:
        actual = actual + 1 if c.isalpha() and c not in VOCALES else 0
        mayor = max(mayor, actual)
    return mayor


def prop_letras_distintas(palabra):
    """Letras distintas / largo. Bajo en las siglas que repiten letra (`ee`, `uu`, `xx`, `iii`)."""
    return len(set(palabra)) / len(palabra) if palabra else 0.0


def atributos(palabras, n_tokens=None):
    """Tabla de atributos, una fila por palabra y en el mismo orden.

    `palabras`: iterable de str (p. ej. `{split}_palabras.parquet["palabra"]`).
    `n_tokens`: iterable de int con los subtokens de cada palabra, o None para dejar el atributo afuera.
    """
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
    assert list(X.columns) == (COLUMNAS if n_tokens is not None else COLUMNAS_FORMA)
    return X


def _pruebas():
    assert _silabas("cómo") == [1, 3] and _silabas("qué") == [1] and _silabas("pbi") == [2]
    # la tilde, sílaba por sílaba
    assert pos_tilde("casa") == 0, "sin tilde"
    assert pos_tilde("qué") == 1 and pos_tilde("quién") == 1, "monosílabas con tilde: aguda"
    assert pos_tilde("cómo") == 2 and pos_tilde("dónde") == 2 and pos_tilde("cuándo") == 2, "interrogativos: grave"
    assert pos_tilde("rápidamente") == 3 and pos_tilde("música") == 3, "esdrújula o antes"
    assert pos_tilde("pbi") == 0, "sin vocales con tilde"
    assert racha_consonantes("transporte") == 3 and racha_consonantes("casa") == 1
    assert racha_consonantes("pbi") == 2 and racha_consonantes("ee") == 0
    assert racha_consonantes("40,000") == 0, "los dígitos y los signos no son consonantes"
    assert prop_letras_distintas("ee") == 0.5 and prop_letras_distintas("casa") == 0.75

    X = atributos(["casa", "cómo", "ee", "whatsapp", "rápidamente", "naciones", "vejez", "pbi", "mcdonald's"],
                  n_tokens=[1, 2, 1, 3, 4, 2, 2, 3, 6])
    assert list(X.columns) == COLUMNAS and len(X) == 9
    f = X.set_index(pd.Index(["casa", "cómo", "ee", "whatsapp", "rápidamente", "naciones", "vejez", "pbi",
                              "mcdonald's"]))
    assert f.loc["casa", "largo"] == 4 and np.isclose(f.loc["casa", "prop_vocales"], 0.5)
    assert f.loc["cómo", "n_acentos"] == 1 and f.loc["cómo", "pos_tilde"] == 2
    assert np.isclose(f.loc["ee", "prop_vocales"], 1.0) and np.isclose(f.loc["ee", "prop_letras_distintas"], 0.5)
    assert f.loc["whatsapp", "doble_consonante_extranjera"] == 1, "pp no existe en español"
    assert f.loc["casa", "doble_consonante_extranjera"] == 0
    assert f.loc["rápidamente", "termina_en_mente"] == 1 and f.loc["casa", "termina_en_mente"] == 0
    assert f.loc["naciones", "termina_en_cion"] == 1, "el morfema, no solo el singular"
    assert f.loc["vejez", "termina_en_ez"] == 1
    assert np.isclose(f.loc["pbi", "prop_vocales"], 1 / 3) and f.loc["pbi", "racha_consonantes"] == 2
    assert f.loc["mcdonald's", COLUMNA_TOKENS] == 6

    # ningún atributo mira mayúsculas ni puntuación final: no hay forma de que entren, pero se verifica el contrato
    assert atributos(["casa"], [1]).equals(atributos(["casa"], [1]).copy()), "determinista"
    assert list(atributos(["casa"]).columns) == COLUMNAS_FORMA, "n_tokens es opcional"
    assert len(atributos([])) == 0, "tabla vacía"
    print("ok")


def _verificar_con_datos(split="val", n=50_000):
    """Con los datos reales: se calcula sin errores y ningún atributo queda constante."""
    from pathlib import Path
    ruta = Path(__file__).resolve().parents[1] / "data" / "processed" / "rf" / f"{split}_palabras.parquet"
    if not ruta.exists():
        return
    meta = pd.read_parquet(ruta, columns=["palabra", "n_tokens"]).head(n)
    X = atributos(meta["palabra"], meta["n_tokens"])
    assert X.notna().all().all(), "hay nulos"
    constantes = [c for c in X.columns if X[c].nunique() == 1]
    assert not constantes, f"atributos constantes: {constantes}"
    print(f"ok con datos ({len(X):,} palabras de {split})")
    print(X.describe().T[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    _pruebas()
    _verificar_con_datos()
