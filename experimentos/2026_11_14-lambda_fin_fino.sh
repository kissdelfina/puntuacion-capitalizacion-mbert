#!/usr/bin/env bash
# Barrido fino del lambda de fin (1,05, 1,10 y 1,15) sobre birnn_3capas_coma1.5_preg1.5. Sigue a
# 2026_11_14-lambda_fin.sh: con 1,25, 1,5 y 2 fin subía apenas (hasta +0,0015) y cap bajaba más (hasta −0,0037), así
# que el promedio no mejoró. Acá se prueba si un empujón chico a fin gana algo sin pagarlo en cap. Ojo: las
# diferencias esperables son del orden del ruido de semilla (~0,0015 en la BiRNN); mirar la tendencia con las de antes.
#
# Contexto de la tanda anterior: importancia de la tarea de puntuación final (lambda de fin) frente a ini y cap, sobre birnn_3capas_coma1.5_preg1.5
# (BiLSTM de 3 capas, dropout 0,2; pesos de clase: coma 1,5, `¿` y `?` 1,5). Los pesos de clase movieron el balance
# precisión/recall dentro de fin; acá se cambia cuánto pesa fin en la pérdida total (--lambdas INI FIN CAP), que es lo
# que más le cuesta al modelo (F1 0,758 contra 0,85 de ini y cap). Con Adam, escalar la pérdida de una tarea casi no
# cambia los pasos de su propia cabeza: el efecto va sobre todo a la LSTM compartida, que pasa a priorizar fin.
# Todo lo demás igual a birnn_3capas (h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau,
# semilla 2026). La mejor época se elige con el F1 promedio en todo val (sin ponderar por lambda).
#
#   bash experimentos/2026_11_14-lambda_fin_fino.sh            # las 3 corridas (~1 h en la 3090)
#   bash experimentos/2026_11_14-lambda_fin_fino.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (lambda 1 es birnn_3capas_coma1.5_preg1.5, ya entrenada):
#   birnn_3capas_coma1.5_preg1.5_lfin1.05   --lambdas 1 1.05 1
#   birnn_3capas_coma1.5_preg1.5_lfin1.1    --lambdas 1 1.1 1
#   birnn_3capas_coma1.5_preg1.5_lfin1.15   --lambdas 1 1.15 1
#
# Qué mirar: si fin sube sin que bajen ini y cap (el promedio), y las clases de fin (resumen y reporte_completo.txt).
# Avisa por ntfy al terminar cada corrida y al final. Retoma: saltea las que ya terminaron.
# Resumen en resultados/rnn/lambda_fin_fino.csv, con λ 1 (coma1.5_preg1.5) y las de 1,25, 1,5 y 2 al lado.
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
  "birnn_3capas_coma1.5_preg1.5_lfin1.05|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --lambdas 1 1.05 1"
  "birnn_3capas_coma1.5_preg1.5_lfin1.1|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --lambdas 1 1.1 1"
  "birnn_3capas_coma1.5_preg1.5_lfin1.15|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --lambdas 1 1.15 1"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5 birnn_3capas_coma1.5_preg1.5_lfin1.25 birnn_3capas_coma1.5_preg1.5_lfin1.5
          birnn_3capas_coma1.5_preg1.5_lfin2)   # para el resumen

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
    m = h.loc[h["valcompleto_f1_promedio"].idxmax()]
    fila = {"corrida": n, "mejor_epoca": int(m["epoca"]), "epocas": len(h)}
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
t.to_csv(f"resultados/rnn/{prefijo}lambda_fin_fino.csv", index=False)
print(t.to_string(index=False))
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "Lambda fin fino: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

NOMBRES=()
for c in "${CORRIDAS[@]}"; do NOMBRES+=("${c%%|*}"); done
avisar "Lambda fin fino: arranca" "${#CORRIDAS[@]} corridas en $GPU: ${NOMBRES[*]}" "rocket"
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
    --notas "lambda de fin fino sobre coma 1,5 + preguntas 1,5 (14/11): ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "Lambda fin fino $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi
  avisar "Lambda fin fino $n: $nombre" "Mejor $(mejor_epoca "$nombre") · $(duracion $dt)" "white_check_mark"
done

echo
tabla=$(resumen)
echo "$tabla"
avisar "Lambda fin fino: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Resumen en resultados/rnn/${PREFIJO}lambda_fin_fino.csv" "tada"
