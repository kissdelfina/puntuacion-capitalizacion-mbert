import argparse
import os
import shutil
import tarfile

# ln.txt (La Nación) no viene en el tar: se baja aparte y se copia a data/raw/.
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")

WANTED = {
    "TED.txt",
    "Europarl.txt",
    "GlobalVoices.txt",
    "NewsCommentary11.txt",
    "all_wikis.txt",
    "OpenSubtitles2018.txt",
}

CHUNK = 1 << 20  # 1 MB


def main(tar_path, out_dir=DEFAULT_OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)

    free_gb = shutil.disk_usage(out_dir).free / 1e9
    print(f"Espacio libre: {free_gb:.1f} GB (se necesitan ~11.5 GB)")
    if free_gb < 12:
        print("ATENCIÓN: puede no alcanzar el espacio en disco.")

    pending = set(WANTED)

    # "r|bz2" lee en modo streaming: recorre el archivo una sola vez, en orden.
    with tarfile.open(tar_path, mode="r|bz2") as tar:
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

    if pending:
        print("No se encontraron:", ", ".join(sorted(pending)))
    else:
        print("Listo, se extrajeron todos los subcorpus.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrae subcorpus de raw.tar.bz2")
    parser.add_argument("tar_path", help="Ruta al archivo raw.tar.bz2")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help=f"Carpeta de salida (default: {DEFAULT_OUT_DIR})")
    args = parser.parse_args()
    main(args.tar_path, args.out_dir)