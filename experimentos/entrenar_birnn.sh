#!/usr/bin/env bash
# Entrena la BiRNN final con scripts/entrenar_rnn.py
cd "$(dirname "$0")/.."

uv run python -u scripts/entrenar_rnn.py \
  --nombre birnn_simple \
  --bidireccional \
  --capas 3 \
  --h 512 \
  --dropout 0.4 \
  --pesos-ini 1 1.5 \
  --pesos-fin 1 1.5 1 1.5 \
  --epocas 15 \
  | tee resultados/birnn_simple_log.txt
