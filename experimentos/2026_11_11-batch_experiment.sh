#!/usr/bin/env bash
# Barrido de tamaño de batch (y lr) de la RNN unidireccional, sobre la mejor configuración de Juan
# (c4b_shift3_h512: k 3, h 512, dropout 0). Mide cuánto tarda cada corrida y avisa por ntfy.
#
#   bash experimentos/2026_11_11-batch_experiment.sh            # el barrido completo
#   bash experimentos/2026_11_11-batch_experiment.sh --prueba   # 2 % de train y 1 época por corrida (prueba del script y de la GPU)
#
# - Corre de a una (en paralelo cada época tarda el doble). Si una falla, avisa y sigue con la siguiente.
# - Retoma: una corrida que ya terminó (tiene f1_por_clase.csv) no se repite.
# - Log de cada corrida: resultados/rnn/{nombre}/log.txt. Resumen: resultados/rnn/barrido_batch.csv.
# - lr escalado con la raíz del cambio de batch (base: 256 con 3e-3). La 1024 con 3e-3 separa el efecto del lr.
set -u
cd "$(dirname "$0")/.."

NTFY="https://ntfy.sh/aprendizaje-automatico"
PREFIJO="ib_batch"
EXTRA=()
if [[ "${1:-}" == "--prueba" ]]; then
  PREFIJO="prueba_ib_batch"
  EXTRA=(--escala 0.02 --epocas 1)
fi

# batch:lr
CORRIDAS=("128:2.1e-3" "256:3e-3" "512:4.2e-3" "1024:6e-3" "1024:3e-3")

avisar() {  # avisar "título" "mensaje" [etiquetas]
  curl -s -m 10 -H "Title: $1" -H "Tags: ${3:-hourglass}" -d "$2" "$NTFY" > /dev/null || true
}

duracion() {  # segundos -> "1 h 02 min 03 s"
  local s=$1
  if (( s >= 3600 )); then printf "%d h %02d min %02d s" $((s/3600)) $((s%3600/60)) $((s%60))
  else printf "%d min %02d s" $((s/60)) $((s%60)); fi
}

resumen() {  # F1 de la mejor época y segundos por época, de historial.csv
  uv run python - "$1" <<'EOF'
import sys, pandas as pd
h = pd.read_csv(f"resultados/rnn/{sys.argv[1]}/historial.csv")
m = h.loc[h["val_f1_promedio"].idxmax()]
print(f"{m['val_f1_promedio']:.4f},{int(m['epoca'])},{len(h)},{h['segundos'].mean():.1f},"
      f"{m['val_f1_ini']:.4f},{m['val_f1_fin']:.4f},{m['val_f1_cap']:.4f}")
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "Barrido de batch: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

TABLA="resultados/rnn/barrido_batch.csv"
[[ "$PREFIJO" == prueba_* ]] && TABLA="resultados/rnn/prueba_barrido_batch.csv"
[[ -f "$TABLA" ]] || echo "nombre,batch,lr,gpu,segundos_total,f1_promedio,mejor_epoca,epocas,segundos_por_epoca,ini,fin,cap" > "$TABLA"

avisar "Barrido de batch: arranca" "${#CORRIDAS[@]} corridas en $GPU (${PREFIJO})" "rocket"
T_INICIO=$(date +%s)

for i in "${!CORRIDAS[@]}"; do
  batch=${CORRIDAS[$i]%%:*}
  lr=${CORRIDAS[$i]##*:}
  nombre="${PREFIJO}${batch}_lr${lr}"
  n="$((i + 1))/${#CORRIDAS[@]}"

  if [[ -f "resultados/rnn/$nombre/f1_por_clase.csv" ]]; then
    echo "[$n] $nombre ya estaba; sigo."
    continue
  fi

  echo "[$n] $nombre · batch $batch · lr $lr · $(date '+%H:%M')"
  mkdir -p "resultados/rnn/$nombre"
  t0=$(date +%s)
  uv run python scripts/rnn.py --nombre "$nombre" --k 3 --h 512 --dropout 0 --batch "$batch" --lr "$lr" \
    --notas "barrido de batch: batch $batch, lr $lr ($GPU)" "${EXTRA[@]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "Barrido $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi

  IFS=, read -r f1 mejor epocas seg_ep ini fin cap <<< "$(resumen "$nombre")"
  echo "$nombre,$batch,$lr,$GPU,$dt,$f1,$mejor,$epocas,$seg_ep,$ini,$fin,$cap" >> "$TABLA"
  avisar "Barrido $n: batch $batch, lr $lr" \
    "Tardó $(duracion $dt) · $epocas épocas (~${seg_ep} s c/u) · F1 promedio $f1 en la época $mejor (ini $ini · fin $fin · cap $cap)" \
    "white_check_mark"
done

avisar "Barrido de batch: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Tabla: $TABLA" "tada"
echo "Listo. Resumen en $TABLA"
