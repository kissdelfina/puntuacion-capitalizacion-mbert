import argparse
import os
import shutil
import tarfile

# ln.txt (La Nación) no venía en el tar original: si está en el tar se extrae; si no, se copia aparte a data/raw/.
# Acepta .tar.bz2, .tar.xz o .tar.gz (la compresión se detecta sola).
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


def main(tar_path, out_dir=DEFAULT_OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)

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

    if pending - OPCIONALES:
        print("No se encontraron:", ", ".join(sorted(pending - OPCIONALES)))
    elif pending:
        print("Listo. No vino en el tar (copiarlo aparte a data/raw/):", ", ".join(sorted(pending)))
    else:
        print("Listo, se extrajeron todos los subcorpus.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrae los subcorpus de raw.tar.bz2 / raw.tar.xz")
    parser.add_argument("tar_path", help="Ruta al archivo raw.tar.bz2 o raw.tar.xz")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help=f"Carpeta de salida (default: {DEFAULT_OUT_DIR})")
    args = parser.parse_args()
    main(args.tar_path, args.out_dir)