"""Nivel 0 del dataset: extrae los corpus crudos a data/raw/ (ver docs/plan_datos.md).

    uv run python scripts/extraer_subcorpus.py data/raw.tar.xz                  # los 7 corpus (~3,5 min, ~11,5 GB)
    uv run python scripts/extraer_subcorpus.py data/raw.tar.bz2 --ln-rds ln_arg_subset.rds   # tar original + ln
    uv run python scripts/extraer_subcorpus.py --ln-rds ln_arg_subset.rds       # solo ln, sin tocar el resto

Corpus: Europarl, GlobalVoices, NewsCommentary11, OpenSubtitles2018, TED y all_wikis (`.txt`), más ln (La Nación).
El tar se lee en streaming (una sola pasada, en orden) y acepta .tar.bz2, .tar.xz o .tar.gz: la compresión se
detecta sola. Ningún archivo se carga entero en memoria.

ln no venía en el tar original de la cátedra sino como `ln_arg_subset.rds` (un data frame de R con las columnas
fecha, título y texto; los párrafos de cada artículo separados por " | "). `--ln-rds` lo convierte a
data/raw/ln.txt: un CSV con el índice de pandas como primera columna, que es lo que lee scripts/limpiar.py
(`filas_ln`). El `raw.tar.xz` del grupo ya trae `ln.txt` convertido, así que con ese tar no hace falta.
"""
import argparse
import os
import shutil
import tarfile

DEFAULT_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")

WANTED = {
    "TED.txt",
    "Europarl.txt",
    "GlobalVoices.txt",
    "NewsCommentary11.txt",
    "all_wikis.txt",
    "OpenSubtitles2018.txt",
}
OPCIONALES = {"ln.txt"}

CHUNK = 1 << 20  # 1 MB


def extraer_tar(tar_path, out_dir):
    """Extrae del tar los corpus de WANTED (y ln.txt si viene). Devuelve los que no encontró."""
    free_gb = shutil.disk_usage(out_dir).free / 1e9
    print(f"Espacio libre: {free_gb:.1f} GB (se necesitan ~11.5 GB)")
    if free_gb < 12:
        print("ATENCIÓN: puede no alcanzar el espacio en disco.")

    pending = set(WANTED) | OPCIONALES

    # "r|*" lee en modo streaming (una sola pasada, en orden) y detecta la compresión (bz2, xz o gz).
    with tarfile.open(tar_path, mode="r|*") as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if not member.isfile() or name.startswith("._") or name not in pending:
                continue

            dst_path = os.path.join(out_dir, name)
            print(f"Extrayendo {name} ({member.size / 1e9:.2f} GB)...")

            copied = 0
            next_report = 1e9
            with tar.extractfile(member) as src, open(dst_path, "wb") as dst:
                while chunk := src.read(CHUNK):
                    dst.write(chunk)
                    copied += len(chunk)
                    if copied >= next_report:
                        print(f"  {copied / 1e9:.1f} / {member.size / 1e9:.2f} GB")
                        next_report += 1e9

            print(f"ok: {name}")
            pending.discard(name)
            if not pending:
                break
    return pending


def convertir_ln(rds_path, out_dir):
    """ln_arg_subset.rds -> ln.txt (CSV con índice, fecha, título y texto). El .rds pesa unos cientos de MB y
    pyreadr lo lee entero: es el único archivo que se carga completo, y es chico al lado de los otros corpus."""
    import pandas as pd
    import pyreadr

    df = pd.DataFrame(pyreadr.read_r(rds_path)[None])   # un .rds no tiene nombre de objeto: la clave es None
    destino = os.path.join(out_dir, "ln.txt")
    df.to_csv(destino)
    print(f"ok: ln.txt ({len(df):,} artículos, desde {os.path.basename(rds_path)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tar_path", nargs="?", help="raw.tar.bz2, raw.tar.xz o raw.tar.gz (opcional con --ln-rds)")
    parser.add_argument("--ln-rds", help="ln_arg_subset.rds: lo convierte a ln.txt")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"carpeta de salida (default: {DEFAULT_OUT_DIR})")
    args = parser.parse_args()
    if not args.tar_path and not args.ln_rds:
        parser.error("hace falta el tar, --ln-rds o los dos")
    os.makedirs(args.out_dir, exist_ok=True)

    pending = extraer_tar(args.tar_path, args.out_dir) if args.tar_path else set()
    if args.ln_rds:
        convertir_ln(args.ln_rds, args.out_dir)
        pending.discard("ln.txt")

    if pending - OPCIONALES:
        print("No se encontraron:", ", ".join(sorted(pending - OPCIONALES)))
    elif pending:
        print("Listo. ln.txt no vino en el tar: convertirlo con --ln-rds ln_arg_subset.rds")
    else:
        print("Listo.")


if __name__ == "__main__":
    main()
