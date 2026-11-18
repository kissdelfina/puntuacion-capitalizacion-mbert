# Lee y escribe el CSV de la cátedra. Los modelos predicen por palabra: al escribir, el ¿ va al primer token de la
# palabra, el signo final al último y la capitalización a todos.
import re

import numpy as np
import pandas as pd

COLUMNAS_ENTRADA = ["instancia_id", "token_id", "token"]
COLUMNAS_SALIDA = COLUMNAS_ENTRADA + ["punt_inicial", "punt_final", "capitalización"]
SIMBOLO_INI = {0: "", 1: "¿"}
SIMBOLO_FIN = {0: "", 1: ",", 2: ".", 3: "?"}

ALNUM = re.compile(r"[^\W_]", re.UNICODE)


# Un token sigue la palabra anterior si empieza con ##, si es un signo pegado adentro de la palabra o si viene
# después de esos signos: willow's es will ##ow ' s (la consigna lo muestra con mcdonald's). Con solo mirar ##
# se agrupa bien el 99,43 % de los tokens de val; así, el 99,99 %.
def agrupar(piezas, instancias):
    palabra, salida, tras_signo, hay_alnum = -1, [], False, False
    for i, p in enumerate(piezas):
        p = str(p)
        limpio = p.removeprefix("##")
        alnum = bool(ALNUM.search(limpio))
        if i == 0 or instancias[i] != instancias[i - 1]:
            nueva, tras_signo, hay_alnum = True, False, alnum
        elif p.startswith("##"):
            nueva, hay_alnum = False, hay_alnum or alnum
        elif not alnum and hay_alnum:  # signo adentro de la palabra
            nueva, tras_signo = False, True
        elif alnum and tras_signo:
            nueva, tras_signo = False, False
        else:
            nueva, tras_signo, hay_alnum = True, False, alnum
        palabra += nueva
        salida.append(palabra)
    return np.array(salida, dtype=np.int64)


def leer(ruta):
    t = pd.read_csv(ruta, dtype={"instancia_id": str, "token_id": np.int64, "token": str}, keep_default_na=False)
    t = t[[c for c in t.columns if c in COLUMNAS_SALIDA]].reset_index(drop=True)
    t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
    return t


# una fila por palabra, con su primer y último token
def palabras(tokens):
    p = tokens["palabra"].to_numpy()
    primero = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    ultimo = np.r_[primero[1:] - 1, len(p) - 1]
    piezas = tokens["token"].astype(str).str.removeprefix("##").to_numpy()
    texto = [("".join(piezas[a:b + 1])) for a, b in zip(primero, ultimo)]
    return pd.DataFrame({"instancia_id": tokens["instancia_id"].to_numpy()[primero], "palabra": p[primero],
                         "texto": texto, "n_tokens": (ultimo - primero + 1).astype(np.int16),
                         "primero": primero, "ultimo": ultimo})


def expandir(tokens, pred):
    pred = np.asarray(pred)
    pal = palabras(tokens)
    assert len(pred) == len(pal)
    ini = np.zeros(len(tokens), np.int8); fin = np.zeros(len(tokens), np.int8)
    cap = np.repeat(pred[:, 2], pal["n_tokens"].to_numpy())
    ini[pal["primero"].to_numpy()] = pred[:, 0]
    fin[pal["ultimo"].to_numpy()] = pred[:, 1]
    salida = tokens.copy()
    salida["punt_inicial"] = [SIMBOLO_INI[v] for v in ini]
    salida["punt_final"] = [SIMBOLO_FIN[v] for v in fin]
    salida["capitalización"] = cap
    return salida.drop(columns="palabra")


def escribir(tokens, pred, ruta):
    salida = expandir(tokens, pred)[COLUMNAS_SALIDA]
    salida.to_csv(ruta, index=False)  # pandas ya pone la coma entre comillas, como pide la consigna
    return salida


# el ejemplo de la consigna: (token, token_id, punt_inicial, punt_final, capitalización)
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
    assert list(pal["texto"]) == PALABRAS_EJEMPLO
    assert pal.loc[pal.texto == "mcdonald's", "n_tokens"].item() == 6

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
    con_coma = expandir(tokens, np.where(np.arange(33).reshape(11, 3) % 3 == 1, 1, 0))
    buf = io.StringIO(); con_coma[COLUMNAS_SALIDA].to_csv(buf, index=False)
    assert '","' in buf.getvalue()

    # agrupar: casos sueltos
    casos = {("hola",): ["hola"], ("will", "##ow", "'", "s"): ["willow's"],
             ("60", ",", "000"): ["60,000"], ("http", ":", "/", "/", "x"): ["http://x"],
             ("a", "b"): ["a", "b"], ("formula", "_", "3"): ["formula_3"]}
    for piezas, esperadas in casos.items():
        t = pd.DataFrame({"instancia_id": ["1"] * len(piezas), "token_id": range(len(piezas)), "token": piezas})
        t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
        assert list(palabras(t)["texto"]) == esperadas
    # un signo al principio de la instancia es su propia palabra, no pega lo que sigue
    t = pd.DataFrame({"instancia_id": ["1"] * 2, "token_id": [0, 1], "token": ["-", "hola"]})
    t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
    assert list(palabras(t)["texto"]) == ["-", "hola"]
    # las instancias no se mezclan
    t = pd.DataFrame({"instancia_id": ["1", "2"], "token_id": [0, 1], "token": ["a", "##b"]})
    t["palabra"] = agrupar(t["token"].to_numpy(), t["instancia_id"].to_numpy())
    assert list(palabras(t)["texto"]) == ["a", "b"]
    print("ok")


if __name__ == "__main__":
    _pruebas()
