---
title: Puntuación y mayúsculas
emoji: ✍️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Restaura puntuación y mayúsculas en español con RNN
---

# Puntuación y mayúsculas con RNN

Demo del Trabajo Práctico II de Aprendizaje Automático II: a partir de texto en español en minúsculas y sin signos,
predice `¿` al inicio de cada palabra, `,` `.` `?` al final y la capitalización (minúscula, inicial, mixta o todo en
mayúsculas). Los modelos usan solo los embeddings estáticos de `bert-base-multilingual-cased` y una LSTM.

- `app.py`: la página (Gradio).
- `codigo/`: copia de los scripts del TP que hacen la predicción (`predecir.py`, `rnn.py`, `etiquetas.py`, `metricas.py`).
- `modelos/`: los pesos de cada RNN (sin la tabla de embeddings, que se lee del modelo oficial de mBERT al arrancar).
