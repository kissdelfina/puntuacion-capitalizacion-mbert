"""Servidor para probar los modelos desde otra computadora: carga las RNN una vez (en la máquina con los modelos,
p. ej. la del laboratorio) y sirve una página donde se escribe una frase y se ve qué devuelve cada modelo.

En la máquina con los modelos (por ejemplo, dentro de tmux):
    uv run python scripts/servidor.py --modelos rnn_basica birnn_basica

Desde tu computadora, un túnel SSH y después abrir http://localhost:8000 en el navegador:
    ssh -N -L 8000:localhost:8000 usuario@maquina-del-laboratorio

Por defecto escucha solo en 127.0.0.1 (a la página se llega solo por el túnel). También responde JSON:
    curl -s localhost:8000/predecir -d '{"texto": "hola como estas"}'
Las predicciones son las de scripts/predecir.py (mismo preprocesamiento y mismas reglas por palabra).
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import predecir as P  # noqa: E402
import rnn as R  # noqa: E402

PAGINA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Puntuación y mayúsculas</title>
<style>
  :root { --fondo: #fafaf8; --tinta: #1d1d1b; --suave: #6b6b66; --linea: #deddd6; --acento: #2f5d8a; }
  @media (prefers-color-scheme: dark) { :root { --fondo: #1a1a19; --tinta: #ecebe6; --suave: #a3a29b;
    --linea: #3a3a37; --acento: #8fb5dc; } }
  body { background: var(--fondo); color: var(--tinta); font: 16px/1.5 system-ui, sans-serif; margin: 0; }
  main { max-width: 820px; margin: 0 auto; padding: 32px 16px; }
  h1 { font-size: 1.3rem; margin: 0 0 4px; } p.sub { color: var(--suave); margin: 0 0 20px; }
  textarea { width: 100%; box-sizing: border-box; min-height: 90px; font: inherit; padding: 10px;
    background: transparent; color: inherit; border: 1px solid var(--linea); border-radius: 6px; }
  button { margin-top: 8px; font: inherit; padding: 6px 16px; border-radius: 6px; border: 0;
    background: var(--acento); color: var(--fondo); cursor: pointer; }
  label { color: var(--suave); margin-left: 12px; font-size: .9rem; }
  .modelo { border-top: 1px solid var(--linea); margin-top: 20px; padding-top: 12px; }
  .nombre { color: var(--suave); font-size: .85rem; } .salida { font-size: 1.15rem; margin: 2px 0 8px; }
  table { border-collapse: collapse; font-size: .85rem; width: 100%; } .tabla { overflow-x: auto; }
  td, th { padding: 2px 8px; text-align: left; border-bottom: 1px solid var(--linea); white-space: nowrap; }
  th { color: var(--suave); font-weight: normal; } .p { color: var(--suave); }
</style></head><body><main>
<h1>Puntuación y mayúsculas</h1>
<p class="sub">Modelos: __MODELOS__. Ctrl+Enter para predecir.</p>
<textarea id="texto" placeholder="hola como estas yo bien y vos"></textarea>
<div><button id="ir">Predecir</button><label><input type="checkbox" id="detalle"> detalle por palabra</label></div>
<div id="res"></div>
<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
async function ir() {
  const texto = $("texto").value.trim();
  if (!texto) return;
  $("res").textContent = "…";
  try {
    const r = await fetch("predecir", {method: "POST", body: JSON.stringify({texto})});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.status);
    $("res").innerHTML = Object.entries(d.modelos).map(([n, m]) => {
      let h = `<div class="modelo"><div class="nombre">${esc(n)}</div><div class="salida">${esc(m.salida)}</div>`;
      if ($("detalle").checked) {
        h += `<div class="tabla"><table><tr><th>palabra</th><th>tokens</th><th>¿</th><th>final</th><th>cap</th></tr>`;
        for (const p of m.palabras) h += `<tr><td>${esc(p.palabra)}</td><td>${esc(p.tokens.join(" "))}</td>` +
          `<td>${p.ini === "vacío" ? "" : "¿"} <span class="p">${p.p_ini.toFixed(2)}</span></td>` +
          `<td>${p.fin === "vacío" ? "" : esc(p.fin)} <span class="p">${p.p_fin.toFixed(2)}</span></td>` +
          `<td>${p.cap} <span class="p">${p.p_cap.toFixed(2)}</span></td></tr>`;
        h += `</table></div>`;
      }
      return h + `</div>`;
    }).join("") + `<p class="sub">${d.ms} ms</p>`;
  } catch (e) { $("res").textContent = "Error: " + e.message; }
}
$("ir").onclick = ir;
$("texto").onkeydown = e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) ir(); };
</script></main></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", required=True, help="nombres de corridas de rnn.py (data/modelos/{nombre})")
    ap.add_argument("--ultimo", action="store_true", help="usa ultimo.pt en vez de mejor.pt")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 para aceptar conexiones de la red (sin túnel)")
    ap.add_argument("--puerto", type=int, default=8000)
    a = ap.parse_args()

    from transformers import BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(P.MODELO_BERT)
    tabla = np.load(R.EMB)
    modelos = {n: P.cargar_modelo(R.MODELOS / n / ("ultimo.pt" if a.ultimo else "mejor.pt"), tabla) for n in a.modelos}
    for n, (_, k, ep) in modelos.items():
        print(f"[{n}] época {ep} · k = {k}", flush=True)
    candado = threading.Lock()   # un pedido a la vez por los modelos
    pagina = PAGINA.replace("__MODELOS__", ", ".join(modelos)).encode()

    class Manejador(BaseHTTPRequestHandler):
        def responder(self, codigo, cuerpo, tipo="application/json; charset=utf-8"):
            if not isinstance(cuerpo, bytes):
                cuerpo = json.dumps(cuerpo, ensure_ascii=False).encode()
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.responder(200, pagina, "text/html; charset=utf-8")
            else:
                self.responder(404, {"error": "no existe"})

        def do_POST(self):
            if self.path != "/predecir":
                return self.responder(404, {"error": "no existe"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                texto = json.loads(self.rfile.read(min(n, 100_000)) or b"{}").get("texto", "")
            except (ValueError, AttributeError):
                return self.responder(400, {"error": 'se espera JSON {"texto": "..."}'})
            t0 = time.time()
            out = {}
            with candado:
                for nombre, (modelo, k, _) in modelos.items():
                    salida, filas = P.predecir(modelo, k, tok, texto)
                    for f in filas:
                        for c in ("p_ini", "p_fin", "p_cap"):
                            f[c] = round(float(f[c]), 4)
                    out[nombre] = {"salida": salida, "palabras": filas}
            self.responder(200, {"texto": texto, "modelos": out, "ms": round(1000 * (time.time() - t0))})

        def log_message(self, formato, *args):
            print(f"{self.address_string()} · {formato % args}", flush=True)

    torch.set_grad_enabled(False)
    srv = ThreadingHTTPServer((a.host, a.puerto), Manejador)
    print(f"escuchando en http://{a.host}:{a.puerto} (Ctrl-C para cortar)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
