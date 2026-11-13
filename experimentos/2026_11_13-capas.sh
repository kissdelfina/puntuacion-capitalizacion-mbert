#!/usr/bin/env bash
# Tanda de la noche del 13/11: qué agregan una segunda y una tercera capa a la RNN y a la BiRNN, y cuánto varía el
# resultado con otra semilla. Todo igual a las corridas básicas (LSTM, h 256, lr 1e-3, batch 256, 15 épocas, sin early
# stopping ni plateau) salvo lo que dice cada corrida.
#
#   bash experimentos/2026_11_13-capas.sh            # las 6 corridas (~2-4 h en la 3090)
#   bash experimentos/2026_11_13-capas.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (en orden de importancia):
#   birnn_2capas      BiLSTM de 2 capas (dropout 0,2 entre capas)    vs birnn_basica (1 capa)
#   rnn_2capas        LSTM de 2 capas (dropout 0,2 entre capas)      vs rnn_basica (1 capa)
#   birnn_3capas      BiLSTM de 3 capas (dropout 0,2 entre capas)    ¿sigue mejorando?
#   rnn_3capas        LSTM de 3 capas (dropout 0,2 entre capas)
#   birnn_2capas_s2   birnn_2capas con otra semilla (2027)           ruido entre semillas: ¿las diferencias son reales?
#   rnn_2capas_s2     rnn_2capas con otra semilla (2027)
#
# Avisa por ntfy al terminar cada corrida y al final. Retoma: una corrida que ya terminó no se repite.
# Resumen en resultados/rnn/capas.csv (incluye las básicas si están).
set -u
cd "$(dirname "$0")/.."

NTFY="https://ntfy.sh/aprendizaje-automatico"
PREFIJO=""
EXTRA=(--epocas 15)
if [[ "${1:-}" == "--prueba" ]]; then
  PREFIJO="prueba_"
  EXTRA=(--epocas 1 --escala 0.01)
fi
COMUNES=(--paciencia 0 --sin-plateau)

# nombre|argumentos
CORRIDAS=(
  "birnn_2capas|--bidireccional --capas 2 --dropout 0.2"
  "rnn_2capas|--capas 2 --dropout 0.2"
  "birnn_3capas|--bidireccional --capas 3 --dropout 0.2"
  "rnn_3capas|--capas 3 --dropout 0.2"
  "birnn_2capas_s2|--bidireccional --capas 2 --dropout 0.2 --semilla 2027"
  "rnn_2capas_s2|--capas 2 --dropout 0.2 --semilla 2027"
)
COMPARAR=(rnn_basica birnn_basica)   # para el resumen

avisar() {  # avisar "título" "mensaje" [etiquetas]
  curl -s -m 10 -H "Title: $1" -H "Tags: ${3:-hourglass}" -d "$2" "$NTFY" > /dev/null || true
}

duracion() {  # segundos -> "1 h 02 min" / "12 min 03 s"
  local s=$1
  if (( s >= 3600 )); then printf "%d h %02d min" $((s/3600)) $((s%3600/60))
  else printf "%d min %02d s" $((s/60)) $((s%60)); fi
}

mejor_epoca() {  # nombre -> "época 12 · F1 0.8012 (todo val 0.8100)"
  uv run python - "$1" <<'EOF'
import sys, pandas as pd
h = pd.read_csv(f"resultados/rnn/{sys.argv[1]}/historial.csv")
m = h.loc[h["val_f1_promedio"].idxmax()]
completo = f" (todo val {m['valcompleto_f1_promedio']:.4f})" if "valcompleto_f1_promedio" in h else ""
print(f"época {int(m['epoca'])}/{len(h)} · F1 {m['val_f1_promedio']:.4f}{completo}")
EOF
}

resumen() {  # tabla con la mejor época de cada corrida (y de las básicas, si están)
  uv run python - "$PREFIJO" "${COMPARAR[@]}" -- "${NOMBRES[@]}" <<'EOF'
import sys, pandas as pd
from pathlib import Path
prefijo, resto = sys.argv[1], sys.argv[2:]
i = resto.index("--")
nombres = resto[:i] + [prefijo + n for n in resto[i + 1:]]
filas = []
for n in nombres:
    p = Path(f"resultados/rnn/{n}/historial.csv")
    if not p.exists():
        continue
    h = pd.read_csv(p)
    m = h.loc[h["val_f1_promedio"].idxmax()]
    fila = {"corrida": n, "mejor_epoca": int(m["epoca"]), "epocas": len(h)}
    fila.update({f"comun_{t}": round(m[f"val_f1_{t}"], 4) for t in ["ini", "fin", "cap", "promedio"]})
    if "valcompleto_f1_promedio" in h:
        fila.update({f"completo_{t}": round(m[f"valcompleto_f1_{t}"], 4) for t in ["ini", "fin", "cap", "promedio"]})
    fila["min_por_epoca"] = round(h["segundos"].mean() / 60, 1)
    filas.append(fila)
t = pd.DataFrame(filas)
t.to_csv(f"resultados/rnn/{prefijo}capas.csv", index=False)
print(t.to_string(index=False))
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "Capas: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

NOMBRES=()
for c in "${CORRIDAS[@]}"; do NOMBRES+=("${c%%|*}"); done
avisar "Capas: arranca" "${#CORRIDAS[@]} corridas en $GPU: ${NOMBRES[*]}" "rocket"
T_INICIO=$(date +%s)

for i in "${!CORRIDAS[@]}"; do
  nombre="${PREFIJO}${CORRIDAS[$i]%%|*}"
  read -r -a args <<< "${CORRIDAS[$i]#*|}"
  n="$((i + 1))/${#CORRIDAS[@]}"

  if [[ -f "resultados/rnn/$nombre/f1_por_clase.csv" ]]; then
    echo "[$n] $nombre ya estaba; sigo."
    continue
  fi

  echo "[$n] $nombre · ${args[*]} · $(date '+%H:%M')"
  mkdir -p "resultados/rnn/$nombre"
  t0=$(date +%s)
  uv run python scripts/rnn.py --nombre "$nombre" "${args[@]}" "${COMUNES[@]}" "${EXTRA[@]}" \
    --notas "tanda capas (13/11): ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "Capas $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi
  avisar "Capas $n: $nombre" "Mejor $(mejor_epoca "$nombre") · $(duracion $dt)" "white_check_mark"
done

echo
tabla=$(resumen)
echo "$tabla"
avisar "Capas: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Resumen en resultados/rnn/${PREFIJO}capas.csv" "tada"
