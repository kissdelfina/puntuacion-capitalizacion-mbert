#!/usr/bin/env bash
# Más dropout para h 512 sobre birnn_3capas_coma1.5_preg1.5 (BiLSTM de 3 capas; pesos de clase: coma 1,5, `¿` y `?`
# 1,5; lambdas 1 1 1). En 2026_11_14-tamano_h.sh, h 512 fue la mejor (0,8230 en todo val contra 0,8207 de h 256),
# pero con dropout 0,2 overfittea temprano: la pérdida de val toca su mínimo en la época 5, el pico de F1 está en
# las épocas 5–8 y en la 15 termina en 0,8162 (F1 de train 0,937). Si el dropout frena eso, el pico debería llegar
# más tarde y más alto.
# Todo lo demás igual (lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). La mejor época se
# elige con el F1 promedio en todo val.
#
#   bash experimentos/2026_11_15-h512_dropout.sh            # las 2 corridas (~1 h 30 min en la 3090)
#   bash experimentos/2026_11_15-h512_dropout.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (dropout 0,2 es birnn_3capas_coma1.5_preg1.5_h512, ya entrenada):
#   birnn_3capas_coma1.5_preg1.5_h512_drop03   --h 512 --dropout 0.3
#   birnn_3capas_coma1.5_preg1.5_h512_drop04   --h 512 --dropout 0.4
#
# Qué mirar: F1 promedio y su época, y en el historial si la pérdida de val tarda más en subir (val_perdida contra
# trainm_f1_promedio).
# Avisa por ntfy al terminar cada corrida y al final. Retoma: saltea las que ya terminaron.
# Resumen en resultados/rnn/h512_dropout.csv, con h 256 y h 512 con dropout 0,2 al lado.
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
  "birnn_3capas_coma1.5_preg1.5_h512_drop03|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.3"
  "birnn_3capas_coma1.5_preg1.5_h512_drop04|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5 birnn_3capas_coma1.5_preg1.5_h512)   # para el resumen

avisar() {  # avisar "título" "mensaje" [etiquetas]
  curl -s -m 10 -H "Title: $1" -H "Tags: ${3:-hourglass}" -d "$2" "$NTFY" > /dev/null || true
}

duracion() {  # segundos -> "1 h 02 min" / "12 min 03 s"
  local s=$1
  if (( s >= 3600 )); then printf "%d h %02d min" $((s/3600)) $((s%3600/60))
  else printf "%d min %02d s" $((s/60)) $((s%60)); fi
}

mejor_epoca() {  # nombre -> "época 12 · F1 todo val 0.8190 (común 0.8150)"
  uv run python - "$1" <<'EOF'
import sys, pandas as pd
h = pd.read_csv(f"resultados/rnn/{sys.argv[1]}/historial.csv")
m = h.loc[h["valcompleto_f1_promedio"].idxmax()]
print(f"época {int(m['epoca'])}/{len(h)} · F1 todo val {m['valcompleto_f1_promedio']:.4f} (común {m['val_f1_promedio']:.4f})")
EOF
}

resumen() {  # tabla con la mejor época (por todo val) de cada corrida, y el F1 por clase de su mejor.pt
  uv run python - "$PREFIJO" "${COMPARAR[@]}" -- "${NOMBRES[@]}" <<'EOF'
import json, sys, pandas as pd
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
    m = h.loc[h["valcompleto_f1_promedio"].idxmax()]
    cf = json.loads(Path(f"resultados/rnn/{n}/config.json").read_text())
    hh, capas = cf["h"], cf["capas"]
    # parámetros de la LSTM (2 direcciones; PyTorch usa dos vectores de sesgo) + cabezas lineales (2 + 4 + 4 clases)
    lstm = sum(2 * 4 * (hh * ((768 if c == 0 else 2 * hh) + hh) + 2 * hh) for c in range(capas))
    fila = {"corrida": n, "h": hh, "dropout": cf["dropout"], "parametros": lstm + (2 * hh + 1) * 10, "mejor_epoca": int(m["epoca"]),
            "epocas": len(h)}
    fila.update({f"completo_{t}": round(m[f"valcompleto_f1_{t}"], 4) for t in ["ini", "fin", "cap", "promedio"]})
    fila.update({f"comun_{t}": round(m[f"val_f1_{t}"], 4) for t in ["ini", "fin", "cap", "promedio"]})
    # F1 por clase en todo val, del mejor.pt (en las corridas anteriores al 14/11 puede ser otra época, la del común)
    pc = Path(f"resultados/rnn/{n}/f1_por_clase_completo.csv")
    if pc.exists():
        c = pd.read_csv(pc)
        for tarea, clase, col in [("ini", "¿", "f1_abre"), ("fin", ",", "f1_coma"), ("fin", ".", "f1_punto"),
                                  ("fin", "?", "f1_cierra")]:
            fila[col] = round(c.loc[(c["tarea"] == tarea) & (c["clase"] == clase), "f1"].iloc[0], 4)
    fila["min_por_epoca"] = round(h["segundos"].mean() / 60, 1)
    filas.append(fila)
t = pd.DataFrame(filas)
t.to_csv(f"resultados/rnn/{prefijo}h512_dropout.csv", index=False)
print(t.to_string(index=False))
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "h 512 dropout: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

NOMBRES=()
for c in "${CORRIDAS[@]}"; do NOMBRES+=("${c%%|*}"); done
avisar "h 512 dropout: arranca" "${#CORRIDAS[@]} corridas en $GPU: ${NOMBRES[*]}" "rocket"
T_INICIO=$(date +%s)

for i in "${!CORRIDAS[@]}"; do
  nombre="${PREFIJO}${CORRIDAS[$i]%%|*}"
  read -r -a args <<< "${CORRIDAS[$i]#*|}"
  n="$((i + 1))/${#CORRIDAS[@]}"

  if [[ -f "resultados/rnn/$nombre/f1_por_clase.csv" ]] && head -1 "resultados/rnn/$nombre/historial.csv" | grep -q cap_ultimo; then
    echo "[$n] $nombre ya estaba; sigo."
    continue
  fi

  echo "[$n] $nombre · ${args[*]} · $(date '+%H:%M')"
  mkdir -p "resultados/rnn/$nombre"
  t0=$(date +%s)
  uv run python scripts/rnn.py --nombre "$nombre" "${args[@]}" "${COMUNES[@]}" "${EXTRA[@]}" \
    --notas "dropout para h 512 sobre coma 1,5 + preguntas 1,5 (15/11): ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "h 512 dropout $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi
  avisar "h 512 dropout $n: $nombre" "Mejor $(mejor_epoca "$nombre") · $(duracion $dt)" "white_check_mark"
done

echo
tabla=$(resumen)
echo "$tabla"
avisar "h 512 dropout: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Resumen en resultados/rnn/${PREFIJO}h512_dropout.csv" "tada"
