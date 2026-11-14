#!/usr/bin/env bash
# Peso de los signos de pregunta (`¿` en la cabeza ini y `?` en la fin, los dos juntos porque van de a pares) sobre
# birnn_3capas_coma1.5 (BiLSTM de 3 capas, dropout 0,2, coma con peso 1,5). En esa base el `?` tiene precisión 0,74 y
# recall 0,58, y un 25 % de las preguntas termina con punto; el `¿`, 0,82 y 0,61. Acá se busca si subirles el peso
# mejora el recall sin romper el punto, como pasó con la coma. Todo lo demás igual a birnn_3capas (h 256, lr 1e-3,
# batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026).
#
# Es la primera tanda con el criterio nuevo de rnn.py: la mejor época se elige con el F1 en todo val (no el común).
#
#   bash experimentos/2026_11_14-peso_pregunta.sh            # las 6 corridas (~2 h en la 3090)
#   bash experimentos/2026_11_14-peso_pregunta.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas (todas con --pesos-fin 1 1.5 1 X y --pesos-ini 1 X):
#   birnn_3capas_coma1.5_preg1.25 · _preg1.5 · _preg1.75 · _preg2 · _preg3 · _preg4
#
# Qué mirar: precisión y recall de `¿` y `?`, el F1 del punto y el de la coma (columnas por clase del resumen y
# reporte_completo.txt), contra birnn_3capas_coma1.5 (peso 1 en las preguntas).
# Avisa por ntfy al terminar cada corrida y al final. Retoma: saltea las que ya terminaron.
# Resumen en resultados/rnn/peso_pregunta.csv, con birnn_3capas y birnn_3capas_coma1.5 al lado.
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
  "birnn_3capas_coma1.5_preg1.25|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.25 --pesos-ini 1 1.25"
  "birnn_3capas_coma1.5_preg1.5|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5"
  "birnn_3capas_coma1.5_preg1.75|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 1.75 --pesos-ini 1 1.75"
  "birnn_3capas_coma1.5_preg2|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 2 --pesos-ini 1 2"
  "birnn_3capas_coma1.5_preg3|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 3 --pesos-ini 1 3"
  "birnn_3capas_coma1.5_preg4|--bidireccional --capas 3 --dropout 0.2 --pesos-fin 1 1.5 1 4 --pesos-ini 1 4"
)
COMPARAR=(birnn_3capas birnn_3capas_coma1.5)   # para el resumen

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
t.to_csv(f"resultados/rnn/{prefijo}peso_pregunta.csv", index=False)
print(t.to_string(index=False))
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "Peso pregunta: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

NOMBRES=()
for c in "${CORRIDAS[@]}"; do NOMBRES+=("${c%%|*}"); done
avisar "Peso pregunta: arranca" "${#CORRIDAS[@]} corridas en $GPU: ${NOMBRES[*]}" "rocket"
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
    --notas "peso de ¿ y ? sobre coma 1,5 (14/11): ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "Peso pregunta $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi
  avisar "Peso pregunta $n: $nombre" "Mejor $(mejor_epoca "$nombre") · $(duracion $dt)" "white_check_mark"
done

echo
tabla=$(resumen)
echo "$tabla"
avisar "Peso pregunta: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Resumen en resultados/rnn/${PREFIJO}peso_pregunta.csv" "tada"
