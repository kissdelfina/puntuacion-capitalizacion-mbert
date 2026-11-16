#!/usr/bin/env bash
# Extensión (sugerida por los profes para el final): ajustar la tabla de embeddings de mBERT en vez de dejarla
# congelada. Parte del mejor modelo hasta ahora, birnn_3capas_coma1.5_preg1.5_h512_drop04 (0,8248 en todo val), con
# la misma config y una sola diferencia: --lr-emb 1e-4. La tabla arranca en los embeddings de mBERT y se entrena con
# lr 1e-4 (10 veces menos que la red: son 92M de parámetros contra ~18M); mismo weight decay (1e-4).
# Solo cambian las filas de los tokens que aparecen en train (32.802 de 119.547; en val, el 0,025 % de los tokens
# no aparece en train y conserva el embedding original de mBERT).
# Todo lo demás igual (BiLSTM de 3 capas, h 512, dropout 0,4; pesos de clase: coma 1,5, `¿` y `?` 1,5; lambdas 1 1 1;
# lr 1e-3, batch 256, 15 épocas, sin early stopping ni plateau, semilla 2026). Mejor época por F1 promedio en todo val.
#
#   bash experimentos/2026_11_16-embeddings.sh            # las corridas (~50 min cada una en la 3090)
#   bash experimentos/2026_11_16-embeddings.sh --prueba   # 1 % de train y 1 época, para probar el script
#
# Corridas:
#   birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-4   --h 512 --dropout 0.4 --lr-emb 1e-4
#   birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-3   --h 512 --dropout 0.4 --lr-emb 1e-3   (agregada el 16/11)
# Con 1e-4 dio 0,8237 en todo val contra 0,8248 de drop04 (dentro del ruido). La de 1e-3 prueba el otro extremo: la
# tabla con el mismo lr que la red. Como el script saltea las corridas terminadas, volver a correrlo hace solo esta.
#
# Disco: la tabla entrenada va en cada checkpoint (~370 MB más por .pt), así que con --sin-epocas se guardan solo
# ultimo.pt y mejor.pt (~0,8 GB). La mejor época ya se elige con todo val, así que no hace falta reelegir_epoca.py.
# Qué mirar: si el F1 sube respecto de drop04 más allá del ruido entre semillas (~0,002) y si el overfitting
# aparece antes (pérdida de val mínima más temprano).
# Avisa por ntfy al terminar cada corrida y al final. Retoma: saltea las que ya terminaron.
# Resumen en resultados/rnn/embeddings.csv, con drop04 (tabla congelada) al lado.
set -u
cd "$(dirname "$0")/.."

NTFY="https://ntfy.sh/aprendizaje-automatico"
PREFIJO=""
EXTRA=(--epocas 15)
if [[ "${1:-}" == "--prueba" ]]; then
  PREFIJO="prueba_"
  EXTRA=(--epocas 1 --escala 0.01)
fi
COMUNES=(--paciencia 0 --sin-plateau --sin-epocas)

# nombre|argumentos
CORRIDAS=(
  "birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-4|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4 --lr-emb 1e-4"
  "birnn_3capas_coma1.5_preg1.5_h512_drop04_emb1e-3|--bidireccional --capas 3 --pesos-fin 1 1.5 1 1.5 --pesos-ini 1 1.5 --h 512 --dropout 0.4 --lr-emb 1e-3"
)
COMPARAR=(birnn_3capas_coma1.5_preg1.5_h512_drop04)   # para el resumen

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
    fila = {"corrida": n, "h": hh, "dropout": cf["dropout"], "lr_emb": cf.get("lr_emb", 0), "parametros": lstm + (2 * hh + 1) * 10, "mejor_epoca": int(m["epoca"]),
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
t.to_csv(f"resultados/rnn/{prefijo}embeddings.csv", index=False)
print(t.to_string(index=False))
EOF
}

if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No hay GPU visible para torch; corto." >&2
  avisar "embeddings: sin GPU" "torch no ve ninguna GPU; no se corrió nada." "x"
  exit 1
fi
GPU=$(uv run python -c "import torch; print(torch.cuda.get_device_name(0))")

NOMBRES=()
for c in "${CORRIDAS[@]}"; do NOMBRES+=("${c%%|*}"); done
avisar "embeddings: arranca" "${#CORRIDAS[@]} corridas en $GPU: ${NOMBRES[*]}" "rocket"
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
    --notas "embeddings entrenables sobre drop04 (16/11): ${args[*]}" 2>&1 | tee "resultados/rnn/$nombre/log.txt"
  estado=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))

  if (( estado != 0 )); then
    avisar "embeddings $n: falló $nombre" "Salió con código $estado a los $(duracion $dt). Ver resultados/rnn/$nombre/log.txt" "x"
    continue
  fi
  avisar "embeddings $n: $nombre" "Mejor $(mejor_epoca "$nombre") · $(duracion $dt)" "white_check_mark"
done

echo
tabla=$(resumen)
echo "$tabla"
avisar "embeddings: terminado" "Total $(duracion $(( $(date +%s) - T_INICIO ))). Resumen en resultados/rnn/${PREFIJO}embeddings.csv" "tada"
