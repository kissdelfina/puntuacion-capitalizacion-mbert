# Lo que comparten todas las tandas. Cada tanda define CORRIDAS ("nombre|argumentos de scripts/rnn.py"), COMPARAR
# (corridas viejas que van al resumen) y NOTAS, y llama a `correr_tanda "$@"`.
# Con --prueba corre todo al 1 % de train y 1 época, con prefijo prueba_.
# Avisa por ntfy al terminar cada corrida y al final. Si una corrida ya terminó, la saltea.
# El resumen queda en resultados/rnn/<tanda>.csv, con <tanda> el nombre del script sin la fecha.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

NTFY="https://ntfy.sh/aprendizaje-automatico"
COMUNES=(--paciencia 0)
TANDA=$(basename "$0" .sh)
TANDA=${TANDA#*-}

avisar() {  # avisar título mensaje [etiqueta]
  curl -s -m 10 -H "Title: $1" -H "Tags: ${3:-hourglass}" -d "$2" "$NTFY" > /dev/null || true
}

duracion() {  # segundos -> "1 h 02 min" o "12 min 03 s"
  local s=$1
  if (( s >= 3600 )); then printf "%d h %02d min" $((s/3600)) $((s%3600/60))
  else printf "%d min %02d s" $((s/60)) $((s%60)); fi
}

correr_tanda() {
  local prefijo="" extra=(--epocas 15)
  if [[ "${1:-}" == "--prueba" ]]; then
    prefijo="prueba_"
    extra=(--epocas 1 --escala 0.01)
  fi

  if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "No hay GPU visible para torch." >&2
    avisar "$TANDA: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
    exit 1
  fi
  local gpu nombres=() inicio
  gpu=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")
  for c in "${CORRIDAS[@]}"; do nombres+=("${c%%|*}"); done
  avisar "$TANDA: arranca" "${#CORRIDAS[@]} corridas en $gpu: ${nombres[*]}" "rocket"
  inicio=$(date +%s)

  local i nombre args n t0 estado dt
  for i in "${!CORRIDAS[@]}"; do
    nombre="${prefijo}${CORRIDAS[$i]%%|*}"
    read -r -a args <<< "${CORRIDAS[$i]#*|}"
    n="$((i + 1))/${#CORRIDAS[@]}"

    if [[ -f "resultados/rnn/$nombre/f1_por_clase.csv" ]]; then
      echo "[$n] $nombre ya estaba"
      continue
    fi

    echo "[$n] $nombre: ${args[*]} ($(date '+%H:%M'))"
    mkdir -p "resultados/rnn/$nombre"
    t0=$(date +%s)
    uv run python -u scripts/rnn.py --nombre "$nombre" "${args[@]}" "${COMUNES[@]}" "${extra[@]}" \
      --notas "$NOTAS: ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
    estado=${PIPESTATUS[0]}
    dt=$(( $(date +%s) - t0 ))

    if (( estado != 0 )); then
      avisar "$TANDA $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
      continue
    fi
    avisar "$TANDA $n: $nombre" "$(uv run python experimentos/resumen.py "$nombre") ($(duracion $dt))" "white_check_mark"
  done

  echo
  uv run python experimentos/resumen.py --csv "${prefijo}${TANDA}" "${COMPARAR[@]}" "${nombres[@]/#/$prefijo}"
  avisar "$TANDA: terminado" "Total $(duracion $(( $(date +%s) - inicio ))). Resumen en resultados/rnn/${prefijo}${TANDA}.csv" "tada"
}
