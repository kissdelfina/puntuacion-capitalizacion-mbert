# Restauración de puntuación y capitalización en español con embeddings de mBERT

**[Probá la demo →](https://devbox.tail2005f1.ts.net/)** escribí una frase sin signos ni mayúsculas y el modelo la puntúa. (La demo corre en una máquina del grupo y puede no estar disponible siempre.)

Dado un texto en minúscula y sin signos, el modelo predice para cada palabra:

- **puntuación inicial**: nada o `¿`
- **puntuación final**: nada, `,`, `.` o `?`
- **capitalización**: minúscula, inicial mayúscula, mixta (`McDonald`) o todo mayúscula

Las únicas representaciones permitidas son los **embeddings estáticos** de `bert-base-multilingual-cased`. No se usa el
transformer, solo su tabla de embeddings y su tokenizador. Es el Trabajo Práctico II de Aprendizaje Automático
(FCEN, UBA, 2026), hecho en grupo.

## Resultados

F1 macro a nivel palabra, en **test** (10,5 M palabras, evaluado una sola vez al final):

| Modelo | ¿ inicial | Puntuación final | Capitalización | Promedio |
|---|---|---|---|---|
| **BiRNN (LSTM 3 capas, h 512)** | **0,852** | **0,763** | **0,862** | **0,826** |

Comparación en validación:

| Modelo | Entrada | Promedio F1 (val) |
|---|---|---|
| Random Forest a.ii | 11 atributos de forma diseñados a mano | 0,445 |
| Random Forest a.i | promedio de los embeddings de mBERT de la palabra | 0,544 |
| RNN unidireccional (LSTM, desfase k = 3) | secuencia de embeddings | 0,783 |
| BiRNN (LSTM 3 capas, h 512, dropout 0,4) | secuencia de embeddings | 0,817 |

Los modelos por palabra no tienen contexto y no pueden distinguir una coma de un punto ni detectar una pregunta. Las
RNN sí lo tienen. La bidireccional además ve el final de la oración, que es lo que define si hace falta el `¿` del
principio. F1 por clase en test: `¿` 0,71 · `,` 0,63 · `.` 0,79 · `?` 0,66 · capitalización mixta 0,73.

<p align="center"><img src="poster/arquitectura.png" width="600"></p>

## Lo que hicimos

- **Datos**: un corpus de 7 fuentes en español (Wikipedia, OpenSubtitles, charlas TED, diarios, etc.), procesadas en
  streaming porque algunas pesan varios GB. Escribimos filtros de limpieza propios para cada fuente, deduplicamos y
  dividimos 70/15/15 por documento. Después armamos ventanas de 20 a 60 palabras, con sobremuestreo de preguntas. En
  total, 25 M palabras de entrenamiento. Detalle en [`docs/plan_datos.md`](docs/plan_datos.md).
- **Random Forest** con dos representaciones: promedio de embeddings (a.i) y atributos de forma de la palabra (a.ii).
  Búsqueda de hiperparámetros en dos etapas, curvas de aprendizaje e importancia de atributos.
- **RNN multitarea** en PyTorch: un LSTM compartido con tres cabezas de clasificación y pérdida con pesos por clase
  para el desbalance. Corrimos más de 80 experimentos sobre capas, tamaño oculto, dropout, pesos de clase, peso de
  cada tarea en la pérdida, desfase k y learning rate. Todos están registrados en
  [`resultados/modelos.csv`](resultados/modelos.csv).
- **Protocolo**: los modelos se eligieron solo con validación y el test se evaluó una única vez, al final.

## Estructura

```
src/tp2/       biblioteca: filtros, etiquetas, métricas, lector del CSV, RNN, atributos
scripts/       pipeline: limpiar → armar_instancias → tokenizar → extraer_embeddings → rf.py / rnn.py → evaluar_test
experimentos/  tandas de corridas de la RNN
notebooks/     análisis exploratorio y de los datos limpios
docs/          planes y resultados de cada modelo, con figuras
resultados/    métricas de cada corrida
poster/        póster de la presentación y scripts de los gráficos
```

## Cómo correrlo

```bash
uv sync
uv run python -m tp2.etiquetas          # pruebas contra los ejemplos de la consigna
uv run python scripts/rnn.py --help
```

Los corpus crudos, los datos procesados y los modelos entrenados no están en el repo por su tamaño.

## Equipo

Iván Agustín Bravo, Delfina Kiss, Eric Lützow Holm, Juan Cruz Mendoza y Marcos Rostan.
