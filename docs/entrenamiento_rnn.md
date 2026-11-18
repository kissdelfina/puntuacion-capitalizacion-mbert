# Cómo se entrenan las RNN y BiRNN

Explicación detallada de `scripts/rnn.py`, el script que entrena todos los modelos de RNN y BiRNN (los datos, el
modelo y la evaluación que usa están en `src/tp2/rnn.py`: `Split`, `RNNMultitarea`, `evaluar`). Los números de
ejemplo son del mejor modelo hasta ahora, `birnn_3capas_coma1.5_preg1.5_h512_drop04`. Los resultados de cada tanda
están en [`experimentos_rnn.md`](experimentos_rnn.md).

## 1. Qué es una instancia

El modelo no ve oraciones sueltas sino **ventanas de texto corrido** (`scripts/armar_instancias.py`):

- Cada documento se corta en ventanas de **20 a 60 palabras**, sin solaparse. El borde cae en un fin de oración,
  salvo en ~8 % de los bordes, que caen a mitad de oración. Así el modelo también ve ventanas que empiezan o
  terminan cortadas, como puede pasar en el test.
- El split se hace **por documento** (`crc32(grupo) % 100`: 0–69 train, 70–84 val, 85–99 test). Las ventanas de un
  mismo documento caen todas en el mismo split, para que no se filtre texto de train a val.
- En train cada corpus tiene una cuota del presupuesto de 25 M de palabras, y las ventanas con pregunta pueden
  ocupar hasta el 50 % de esa cuota (las preguntas son raras y si no casi no aparecerían). Val y test tienen todas
  sus ventanas, con la distribución natural.

| Split | Ventanas | Palabras | Tokens |
|---|---|---|---|
| train | 629.202 | 24,96 M | 33,43 M |
| val | 256.541 | 10,17 M | 13,64 M |

Una ventana tiene en promedio **53 tokens**: el 90 % está entre 29 y 79, y la más larga tiene 232.

## 2. Entrada y etiquetas

Cada ventana pasa por `etiquetas.etiquetar`, que la deja como la recibe el modelo: palabras en minúscula y sin
signos, cada una con sus tres etiquetas. Después `scripts/tokenizar.py` tokeniza palabra por palabra con el
tokenizador de `bert-base-multilingual-cased`, **sin `[CLS]` ni `[SEP]`**. Las etiquetas pasan a los tokens como pide
la consigna:

| Tarea | Clases | En qué tokens de la palabra |
|---|---|---|
| `ini` (puntuación inicial) | nada, `¿` | el **primero** |
| `fin` (puntuación final) | nada, `,`, `.`, `?` | el **último** |
| `cap` (capitalización) | 0 minúscula, 1 inicial, 2 mixta, 3 todo mayúscula | **todos** |

Ejemplo: «¿Dónde vive McDonald's?» → `donde vive mcdonald's`. Si `mcdonald's` se tokenizara como `mc ##don ##ald
##'s`, el `¿` iría en `donde`, el `?` en `##'s`, y el cap 2 en los cuatro tokens.

## 3. Los datos en la GPU

Todo train y todo val se cargan **enteros en la GPU** al empezar (tarda ~1 s) como arreglos planos, con un elemento
por token:

- `ids`: el token_id de cada token, con los 33 M de train uno detrás del otro.
- `y[ini]`, `y[fin]`, `y[cap]`: la etiqueta de cada token.
- `primero`, `ultimo`: si el token es el primero o el último de su palabra.
- `offsets`, `largos`: dónde empieza cada ventana en esos arreglos y cuántos tokens tiene.

No hay `DataLoader`: cada batch se arma indexando estos arreglos directamente en la GPU. Así el entrenamiento no
espera a la CPU.

## 4. Cómo se arman los batches

Batch de **256 ventanas**. El problema: las ventanas tienen largos distintos y en un batch todas tienen que medir lo
mismo, así que las cortas se rellenan con `[PAD]` (id 0) hasta el largo de la más larga. Si se mezclan al azar,
**el 44 % de cada batch es padding**: casi la mitad del cómputo, desperdiciado.

Por eso se agrupan por largo, sin perder el azar (`Split.batches`). En cada época:

1. Se **mezclan** todas las ventanas de train al azar.
2. Se cortan en **bloques de 50 batches** (12.800 ventanas).
3. Dentro de cada bloque se **ordenan por largo** y se cortan en batches de 256. Cada batch queda con ventanas de
   largo parecido.
4. Se **mezcla el orden de los batches**, para que no vayan siempre de cortos a largos.

Con esto el padding baja al **3,3 %**. Cada época son **2.458 batches**, y cada batch tiene ~13.600 tokens reales.
Como el orden de las ventanas y de los batches cambia en cada época, ningún batch se repite.

Dentro de un batch (`Split.batch`), el padding va a la derecha. Junto con la entrada se arman tres **máscaras**:

- `ini`: tokens reales que son el primero de su palabra.
- `fin`: tokens reales que son el último de su palabra.
- `cap`: todos los tokens reales.

## 5. El modelo

```
token_ids (B, T)
  → Embedding de mBERT, congelado           (B, T, 768)
  → LSTM bidireccional, 3 capas, h 512      (B, T, 1024)    [dropout entre capas]
  → Dropout                                 (B, T, 1024)
  → 3 cabezas lineales: ini (2), fin (4), cap (4)
```

- **Embeddings:** la tabla estática de mBERT (`word_embeddings`, 119.547 × 768, extraída por
  `scripts/extraer_embeddings.py`), cargada con `nn.Embedding.from_pretrained(freeze=True)`. **No se entrena**: no
  recibe gradiente y no se guarda en los checkpoints.
- **LSTM:** en la BiRNN, cada capa tiene una LSTM que lee de izquierda a derecha y otra de derecha a izquierda, y se
  concatenan sus salidas (2 × 512 = 1024). La capa siguiente recibe esa concatenación.
- **Padding en la BiRNN:** el batch se empaqueta con `pack_padded_sequence` usando el largo real de cada ventana. Si
  no, la dirección hacia atrás empezaría leyendo `[PAD]` y llegaría contaminada a los tokens reales. En la RNN
  unidireccional no hace falta: el padding está a la derecha y la LSTM llega a él después de los tokens reales.
- **Cabezas:** una capa lineal por tarea, que se aplica a cada token. Las tres comparten toda la LSTM: es un modelo
  **multitarea**.
- **Parámetros:** 17,86 M entrenables con h 512 (5,26 M con h 256), casi todos en la LSTM.

## 6. Dropout

El dropout apaga al azar una fracción `p` de las activaciones durante el entrenamiento, para que la red no dependa
de unidades puntuales y overfittee menos. Con `--dropout 0.4`:

- **Dónde:** se aplica a la salida de cada capa de la LSTM.
  - Entre la capa 1 y la 2, y entre la 2 y la 3, lo aplica `nn.LSTM` (su parámetro `dropout`).
  - A la salida de la capa 3, antes de las cabezas, lo aplica el `nn.Dropout` del modelo.
  - Con 1 sola capa, solo se aplica el de antes de las cabezas.
- **Dónde no se aplica:**
  - A los embeddings de entrada.
  - A las conexiones recurrentes de la LSTM (el estado que pasa de un token al siguiente dentro de una capa).
- **Cómo:** cada número de la salida (cada unidad, en cada token, en cada ventana) se pone en 0 con probabilidad 0,4,
  con una máscara nueva en cada batch. Los que quedan se multiplican por 1 / 0,6 para que el valor esperado no
  cambie. Por eso al evaluar no hay que reescalar nada.
- **Al evaluar:** `modelo.eval()` lo apaga. Las predicciones de val y test usan la red entera y son
  deterministas.

Efecto medido (tanda 7): con h 512, pasar de dropout 0,2 a 0,4 bajó el F1 de train en la época 15 de 0,937 a
0,909, hizo más lenta la suba de la pérdida de val y mejoró el mejor F1 de val de 0,8230 a 0,8248. Desde 0,5 empieza
a perder.

## 7. La pérdida

Para cada tarea se calcula la entropía cruzada **solo en los tokens de su máscara**: `¿` en el primer token de cada
palabra, el signo final en el último, la capitalización en todos. El padding nunca entra.

```
L_t     = CrossEntropy(logits_t[máscara_t], etiquetas_t[máscara_t], weight = pesos_t)
pérdida = λ_ini · L_ini + λ_fin · L_fin + λ_cap · L_cap
```

- **Pesos de clase** (`--pesos-ini`, `--pesos-fin`): con pesos, PyTorch hace un **promedio ponderado**, dividiendo
  por la suma de los pesos del batch. Por eso importa la proporción entre las clases, no la escala.
  - En el mejor modelo, `--pesos-fin 1 1.5 1 1.5` hace que cada coma y cada `?` cuenten 1,5 veces lo que cuenta una
    palabra sin signo o con punto. `--pesos-ini 1 1.5` hace lo mismo con el `¿`.
  - Multiplicar todos los pesos por lo mismo no cambia nada.
- **Lambdas** (`--lambdas`): cuánto pesa cada tarea en la suma. En el mejor modelo, 1 1 1.
- La pérdida que se **registra** en el historial es la entropía cruzada **sin** pesos, sumada en las tres tareas, para
  que sea comparable entre corridas con pesos distintos.

## 8. Optimización

| Qué | Valor |
|---|---|
| Optimizador | AdamW, lr 1e-3, weight decay 1e-4 (sobre todos los parámetros entrenables) |
| Recorte de gradiente | norma global 1,0 (`clip_grad_norm_`), contra los picos típicos de las LSTM |
| Épocas | 15 fijas, sin early stopping (`--paciencia 0`) y con lr fijo |
| Semilla | 2026 (inicialización con `torch.manual_seed`, orden de los batches con `np.random.default_rng`) |

Cada paso: armar el batch → forward → pérdida → `backward` → recorte → `step`. Las 15 épocas se corren completas y
la mejor se elige al final (sección 10). Así se ve la curva entera y se puede analizar el overfitting.

## 9. Evaluación al final de cada época

Con la red en modo evaluación (sin dropout), en batches de 1.024 ventanas ordenadas por largo, se evalúa:

1. **Una muestra fija de train:** 1/50 de las ventanas (12.584), siempre las mismas en todas las corridas. Es la
   columna `trainm_*` del historial y sirve para comparar el F1 de train con el de val sin recorrer todo train.
2. **Todo val:** 256.541 ventanas, ~10,2 M de palabras. Columnas `valcompleto_*`.
3. **El conjunto común:** ~200 mil palabras de val, las mismas con las que se evalúa RF, para comparar contra RF.
   Columnas `val_*`.

Para medir a nivel palabra, como pide la consigna, se pasa de tokens a palabras así:

- `¿`: lo que predijo el **primer** token de la palabra.
- Signo final: lo que predijo el **último** token.
- Capitalización:
  - En la RNN, la del **último** token, que es el único que ya leyó la palabra entera.
  - En la BiRNN, el **promedio de las probabilidades** de todos sus tokens, que ya la vieron entera desde los dos
    lados.

En todos los casos la clase es el **argmax**, sin corregir por la frecuencia de cada clase. El F1 es **macro** sobre
las clases fijas de cada tarea (2, 4 y 4), y el "promedio" es la media de las tres tareas.

## 10. Elección del modelo y checkpoints

- La mejor época es la de mayor **F1 promedio en todo val**. Hasta el 14/11 se elegía con el conjunto común, que con
  ~200 mil palabras es mucho más ruidoso.
- Archivos en `data/modelos/<corrida>/` (no van al repo):
  - `epoca_NN.pt`: los pesos de cada época, para poder reevaluar cualquiera.
  - `ultimo.pt`: la última época, con el estado del optimizador, para retomar con `--desde`.
  - `mejor.pt`: la mejor época, con el estado del optimizador.
  - Ninguno guarda la tabla de embeddings, que se vuelve a cargar del `.npy`.
- Al terminar, `reportar` escribe en `resultados/rnn/<corrida>/` los reportes del mejor modelo, en el conjunto común
  y en todo val (`*_completo`): F1 por clase, por corpus, matriz de confusión y reporte. También agrega dos filas a
  `resultados/modelos.csv`.

## 11. Costo

En la RTX 3090, con h 512, cada época tarda ~2,9 min: ~2,5 min de entrenamiento y el resto de evaluación. Las 15
épocas tardan ~44 min. Con h 256 son 1,2 min por época.

## Opciones de `rnn.py` que no usa el mejor modelo

- `--k`: la salida del token t sale después de leer t + k, para que la RNN unidireccional "vea" algunos tokens
  adelante. Vale 0 en todas las tandas de `experimentos_rnn.md`.
- `--proyeccion`: capa lineal + LayerNorm antes de la LSTM.
- `--cabezas mlp`: cabezas con una capa oculta en vez de lineales.
- `--alfa`: pesos de clase automáticos, (1/frecuencia)^alfa.
- `--paciencia`: early stopping si val no mejora en esa cantidad de épocas.

Las corridas B0–B6 de la bidireccional, de antes de estas tandas, sí usaron algunas de estas opciones. Sus resultados
están en `docs/resultados_biRNN.md`.
