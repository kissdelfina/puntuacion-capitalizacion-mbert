"""Parámetros del dataset que comparten los pasos del pipeline (scripts/limpiar.py y scripts/armar_instancias.py):
cuánto texto se toma de cada corpus y con qué semilla. Ver docs/plan_datos.md.
"""
SEED = 42
PRESUPUESTO_TRAIN = 25_000_000   # palabras de train
FRACCION_TRAIN = 0.7             # división 70/15/15 (por grupo, en armar_instancias.py)
# TED se usa entero y no llega al 10 % (70 % de 2,38 M = ~1,67 M de palabras de train de 25 M): lo que falta va a
# OpenSubtitles, que es la otra fuente de preguntas.
PESOS = {"OpenSubtitles": 0.383, "ln": 0.15, "all_wikis": 0.15, "TED": 0.067,
         "Europarl": 0.10, "GlobalVoices": 0.10, "NewsCommentary": 0.05}
