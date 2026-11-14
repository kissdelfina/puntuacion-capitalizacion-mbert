#!/usr/bin/env bash
# Pesos intermedios para la coma, entre 1 y 2, sobre birnn_3capas (BiLSTM de 3 capas, dropout 0,2). En
# experimentos/2026_11_14-peso_coma.sh el peso 2 subió el F1 de la coma (0,606 -> 0,624) a costa del punto, y 3 y 4
# empeoraron todo: acá se busca dónde está el mejor equilibrio entre 1 y 2. Todo lo demás igual a birnn_3capas
# (h 256, lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026).
#
#   bash experimentos/2026_11_14-peso_coma_fino.sh            # las 3 corridas (~1 h en la 3090)
#   bash experimentos/2026_11_14-peso_coma_fino.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma1.25   --pesos-fin 1 1.25 1 1
#   birnn_3capas_coma1.5    --pesos-fin 1 1.5 1 1
#   birnn_3capas_coma1.75   --pesos-fin 1 1.75 1 1
#
# Qué mirar: precisión y recall de la coma y el F1 del punto (reporte_completo.txt), junto con las de peso 1 a 4.
# Avisa por ntfy al terminar cada corrida y al final. Retoma: saltea las que ya terminaron.
# Resumen en resultados/rnn/peso_coma_fino.csv, con birnn_3capas y las de peso 2, 3 y 4 al lado.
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
  "birnn_3capas_coma1.25|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.25 1 1"
  "birnn_3capas_coma1.5|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1"
  "birnn_3capas_coma1.75|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.75 1 1"
)
COMPARAR=(birnn_3capas birnn_3capas_coma2 birnn_3capas_coma3 birnn_3capas_coma4)   # para el resumen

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

resumen() {  # tabla con la mejor época de cada corrida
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
    for r in ["primero", "ultimo", "promedio"]:   # la misma época con cada regla de cap
        if f"valcompleto_f1_cap_{r}" in h:
            fila[f"completo_cap_{r}"] = round(m[f"valcompleto_f1_cap_{r}"], 4)
    fila["min_por_epoca"] = round(h["segundos"].mean() / 60, 1)
    filas.append(fila)
t = pd.DataFrame(filas)
t.to_csv(f"resultados/rnn/{prefijo}peso_coma_fino.csv", index=False)
print(t.to_string(index=False))
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "Peso coma fino: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

NOMBRES=()
for c in "${CORRIDAS[@]}"; do NOMBRES+=("${c%%|*}"); done
avisar "Peso coma fino: arranca" "${#CORRIDAS[@]} corridas en $GPU: ${NOMBRES[*]}" "rocket"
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
    --notas "peso de la coma, intermedios (14/11): ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "Peso coma fino $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi
  avisar "Peso coma fino $n: $nombre" "Mejor $(mejor_epoca "$nombre") · $(duracion $dt)" "white_check_mark"
done

echo
tabla=$(resumen)
echo "$tabla"
avisar "Peso coma fino: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Resumen en resultados/rnn/${PREFIJO}peso_coma_fino.csv" "tada"
