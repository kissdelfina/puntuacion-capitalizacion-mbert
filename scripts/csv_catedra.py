"""Lector y escritor del CSV de la cátedra, compartido por los modelos clásicos (a.i y a.ii).

    python scripts/csv_catedra.py    # pruebas

La cátedra entrega un CSV con una fila por token y tres columnas (`instancia_id`, `token_id`, `token`), y hay que
devolver el mismo archivo con tres columnas más (`punt_inicial`, `punt_final`, `capitalización`). El problema es que
el CSV habla en **tokens** y los modelos clásicos predicen por **palabra**, así que este módulo hace la traducción de
ida y vuelta:

    leer(ruta) -> tokens          una fila por token, con la palabra a la que pertenece
    palabras(tokens)              una fila por palabra, con su texto reconstruido
    escribir(tokens, pred, ruta)  reparte la predicción de cada palabra a sus tokens y escribe el CSV

Cómo lo usa cada modelo (la parte de agrupar es la misma para los dos):

    tokens = leer("test_catedra.csv"); pal = palabras(tokens)
    a.ii:  X = atributos.atributos(pal["texto"], pal["n_tokens"])
    a.i:   X = promedio de los embeddings de tokens["token_id"][primero:ultimo+1] de cada palabra
    pred = np.stack([modelos[t].predict(X) for t in ("ini", "fin", "cap")], axis=1)
    escribir(tokens, pred, "predicciones.csv")

Reglas de la consigna al repartir: `¿` va al **primer** token de la palabra, `,` `.` `?` al **último**, y la
capitalización a **todos**. La coma sale entre comillas, como pide el enunciado.

Agrupar tokens en palabras: un token continúa la palabra anterior si empieza con `##`, o si es un signo pegado
adentro de la palabra, o si viene justo después de esos signos. Hace falta lo segundo porque el tokenizador separa
primero por signos y después parte en subtokens, así que lo que sigue a un signo interno pierde el `##`:
`willow's` = `will` + `##ow` + `'` + `s`, y la consigna confirma que esos tokens son **una sola** palabra
(`mcdonald's` lleva un único `?` en su último token y capitalización 2 en los seis).

Medido contra las palabras verdaderas de `data/processed/tokens/val.parquet` (2,65 M de tokens): la regla de solo
`##` acierta el 99,43 % de los tokens y la de acá el **99,99 %**, sin unir nunca de más. Los 301 errores que quedan
son `[UNK]` haciendo de signo interno (`newell[UNK]s`, donde el original era `’`) y cadenas de caracteres chinos.
Partir una palabra de más es benigno para el formato de salida —el `¿` sigue cayendo en su primer token y el `.` en
el último—, lo que cambia es que los atributos se calculan sobre los pedazos.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNAS_ENTRADA = ["instancia_id", "token_id", "token"]
COLUMNAS_SALIDA = COLUMNAS_ENTRADA + ["punt_inicial", "punt_final", "capitalización"]
SIMBOLO_INI = {0: "", 1: "¿"}
SIMBOLO_FIN = {0: "", 1: ",", 2: ".", 3: "?"}

ALNUM = re.compile(r"[^\W_]", re.UNICODE)      # letra o dígito; el guion bajo no cuenta


def agrupar(piezas, instancias):
    """Índice de palabra (corrido) de cada token. Ver el encabezado del módulo para la regla."""
    palabra, salida, tras_signo, hay_alnum = -1, [], False, False
    for i, p in enumerate(piezas):
        p = str(p)
        limpio = p.removeprefix("##")
        alnum = bool(ALNUM.search(limpio))
        if i == 0 or instancias[i] != instancias[i - 1]:
            nueva, tras_signo, hay_alnum = True, False, alnum
        elif p.startswith("##"):
            nueva, hay_alnum = False, hay_alnum or alnum
        elif not alnum and hay_alnum:          # signo adentro de la palabra: abre o sigue una racha
            nueva, tras_signo = False, True
        elif alnum and tras_signo:             # lo que sigue a la racha es la misma palabra
            nueva, tras_signo = False, False
        else:
            nueva, tras_signo, hay_alnum = True, False, alnum
        palabra += nueva
        salida.append(palabra)
    return np.array(salida, dtype=np.int64)


def leer(ruta):
    """CSV de la cátedra -> una fila por token, con la columna `palabra` (índice corrido de su palabra)."""
    t = pd.read_csv(ruta, dtype={"instancia_id": str, "token_id": np.int64, "token": str}, keep_default_na=False)
    faltan = [c for c in COLUMNAS_ENTRADA if c not in t.columns]
    assert not faltan, f"al CSV le faltan columnas: {faltan}"
    t = t[[c for c in t.columns if c in COLUMNAS_SALIDA]].reset_index(drop=True)
    t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
    return t


def palabras(tokens):
    """Una fila por palabra: instancia, texto reconstruido, cuántos tokens y cuáles (filas `primero` y `ultimo`)."""
    p = tokens["palabra"].to_numpy()
    primero = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    ultimo = np.r_[primero[1:] - 1, len(p) - 1]
    piezas = tokens["token"].astype(str).str.removeprefix("##").to_numpy()
    texto = [("".join(piezas[a:b + 1])) for a, b in zip(primero, ultimo)]
    return pd.DataFrame({"instancia_id": tokens["instancia_id"].to_numpy()[primero], "palabra": p[primero],
                         "texto": texto, "n_tokens": (ultimo - primero + 1).astype(np.int16),
                         "primero": primero, "ultimo": ultimo})


def expandir(tokens, pred):
    """Predicción por palabra (N, 3) -> las tres columnas por token, con las reglas de la consigna."""
    pred = np.asarray(pred)
    pal = palabras(tokens)
    assert len(pred) == len(pal), f"se esperaban {len(pal)} palabras, vinieron {len(pred)}"
    ini = np.zeros(len(tokens), np.int8); fin = np.zeros(len(tokens), np.int8)
    cap = np.repeat(pred[:, 2], pal["n_tokens"].to_numpy())
    ini[pal["primero"].to_numpy()] = pred[:, 0]      # '¿' en el primer token de la palabra
    fin[pal["ultimo"].to_numpy()] = pred[:, 1]       # ',' '.' '?' en el último
    salida = tokens.copy()
    salida["punt_inicial"] = [SIMBOLO_INI[v] for v in ini]
    salida["punt_final"] = [SIMBOLO_FIN[v] for v in fin]
    salida["capitalización"] = cap
    return salida.drop(columns="palabra")


def escribir(tokens, pred, ruta):
    """Escribe el CSV de entrega. La coma queda entre comillas, como pide el enunciado."""
    salida = expandir(tokens, pred)[COLUMNAS_SALIDA]
    salida.to_csv(ruta, index=False)       # QUOTE_MINIMAL: entrecomilla solo lo que lleva coma
    return salida


# ---- el ejemplo de la consigna, para las pruebas ------------------------------------------------------------------
EJEMPLO = [("cu", 10854, "¿", "", 1), ("##ánd", 101439, "", "", 1), ("##o", 10133, "", "", 1),
           ("va", 10321, "", "", 0), ("##mos", 13386, "", "", 0), ("a", 169, "", "", 0),
           ("m", 181, "", "", 2), ("##c", 10350, "", "", 2), ("##dona", 64674, "", "", 2),
           ("##ld", 12620, "", "", 2), ("'", 112, "", "", 2), ("s", 187, "", "?", 2),
           ("ellos", 16169, "", "", 1), ("no", 10192, "", "", 0), ("viene", 12266, "", "", 0),
           ("##n", 10115, "", "", 0), ("hoy", 25235, "", ".", 0), ("dó", 82639, "¿", "", 1),
           ("##nde", 11382, "", "", 1), ("están", 16037, "", "", 0), ("ahora", 29291, "", "?", 0)]
PALABRAS_EJEMPLO = ["cuándo", "vamos", "a", "mcdonald's", "ellos", "no", "vienen", "hoy", "dónde", "están", "ahora"]


def _pruebas():
    import io
    crudo = "instancia_id,token_id,token\n" + "".join(f"1,{i},{t}\n" for t, i, *_ in EJEMPLO)
    tokens = leer(io.StringIO(crudo))
    assert len(tokens) == 21

    pal = palabras(tokens)
    assert list(pal["texto"]) == PALABRAS_EJEMPLO, list(pal["texto"])
    assert pal.loc[pal.texto == "mcdonald's", "n_tokens"].item() == 6, "los 6 tokens son una sola palabra"

    # con las etiquetas verdaderas de la consigna, el CSV reconstruido tiene que ser el de la consigna
    inv_ini = {v: k for k, v in SIMBOLO_INI.items()}
    inv_fin = {v: k for k, v in SIMBOLO_FIN.items()}
    verdad = np.array([[inv_ini[EJEMPLO[a][2]], inv_fin[EJEMPLO[b][3]], EJEMPLO[a][4]]
                       for a, b in zip(pal["primero"], pal["ultimo"])])
    salida = expandir(tokens, verdad)
    esperado = pd.DataFrame([{"instancia_id": "1", "token_id": i, "token": t, "punt_inicial": pi,
                              "punt_final": pf, "capitalización": c} for t, i, pi, pf, c in EJEMPLO])
    pd.testing.assert_frame_equal(salida[COLUMNAS_SALIDA], esperado[COLUMNAS_SALIDA], check_dtype=False)

    # la coma se escribe entre comillas
    with_coma = expandir(tokens, np.where(np.arange(33).reshape(11, 3) % 3 == 1, 1, 0))
    buf = io.StringIO(); with_coma[COLUMNAS_SALIDA].to_csv(buf, index=False)
    assert '","' in buf.getvalue(), "la coma tiene que ir entre comillas"

    # agrupar: casos sueltos
    casos = {("hola",): ["hola"], ("will", "##ow", "'", "s"): ["willow's"],
             ("60", ",", "000"): ["60,000"], ("http", ":", "/", "/", "x"): ["http://x"],
             ("a", "b"): ["a", "b"], ("formula", "_", "3"): ["formula_3"]}
    for piezas, esperadas in casos.items():
        t = pd.DataFrame({"instancia_id": ["1"] * len(piezas), "token_id": range(len(piezas)), "token": piezas})
        t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
        assert list(palabras(t)["texto"]) == esperadas, (piezas, list(palabras(t)["texto"]))
    # un signo al principio de la instancia es su propia palabra, no pega lo que sigue
    t = pd.DataFrame({"instancia_id": ["1"] * 2, "token_id": [0, 1], "token": ["-", "hola"]})
    t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
    assert list(palabras(t)["texto"]) == ["-", "hola"]
    # las instancias no se mezclan
    t = pd.DataFrame({"instancia_id": ["1", "2"], "token_id": [0, 1], "token": ["a", "##b"]})
    t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
    assert list(palabras(t)["texto"]) == ["a", "b"]
    print("ok")


def _verificar_con_datos():
    """Ida y vuelta sobre el CSV que genera tokenizar.py, que tiene el mismo formato que el de la cátedra."""
    ruta = Path(__file__).resolve().parents[1] / "data" / "processed" / "tokens" / "val.csv"
    if not ruta.exists():
        return
    original = pd.read_csv(ruta, dtype={"instancia_id": str, "token_id": np.int64}, keep_default_na=False)
    tokens = leer(ruta)
    pal = palabras(tokens)
    inv_ini = {v: k for k, v in SIMBOLO_INI.items()}
    inv_fin = {v: k for k, v in SIMBOLO_FIN.items()}
    verdad = np.array([[inv_ini[original["punt_inicial"].iat[a]], inv_fin[original["punt_final"].iat[b]],
                        original["capitalización"].iat[a]] for a, b in zip(pal["primero"], pal["ultimo"])])
    rehecho = expandir(tokens, verdad)
    iguales = (rehecho[COLUMNAS_SALIDA].astype(str).to_numpy() == original[COLUMNAS_SALIDA].astype(str).to_numpy())
    print(f"ok con datos: {len(tokens):,} tokens y {len(pal):,} palabras de {ruta.name}; "
          f"la ida y vuelta reproduce el {100 * iguales.all(axis=1).mean():.3f} % de las filas")
    assert iguales.all(), "la ida y vuelta no reproduce el CSV original"


if __name__ == "__main__":
    _pruebas()
    _verificar_con_datos()
