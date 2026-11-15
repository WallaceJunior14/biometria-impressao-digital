"""Baixa (ou usa um zip local) o ESM oficial do Handbook e instala só o necessário em datasets/.

Automatiza os passos 1–5 de docs/DATASETS.md:
  - fonte: material suplementar do Handbook of Fingerprint Recognition, 3ª ed. (link na página oficial da FVC2004)
  - confere o MD5
  - extrai SÓ: FVC2004 DB1_A/B, FVC2002 Db1_a/b (.tif) e as listas oficiais index_*.MFA/MFR

Por segurança, cada arquivo é gravado com nome validado por regex (nunca com o caminho que vem
dentro do zip).

Uso:
    python setup_datasets.py                                   # baixa (~870 MB) para cache/ e instala
    python setup_datasets.py --zip C:/Users/.../74034_3_En_4_MOESM1_ESM.zip
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fingerprint.utils import resolve_path  # noqa: E402

URL = ("https://static-content.springer.com/esm/chp%3A10.1007%2F978-3-030-83624-5_4/"
       "MediaObjects/74034_3_En_4_MOESM1_ESM.zip")
MD5 = "0412227e3a8c99ab9b0022b8aef9912d"
ZIP_NAME = "74034_3_En_4_MOESM1_ESM.zip"

# (regex sobre o caminho dentro do zip, pasta de destino em datasets/)
RULES = [
    (re.compile(r"(?:^|/)FVC2004/Dbs/DB1_[AB]/(\d+_\d+\.tif)$", re.I), "FVC2004_DB1"),
    (re.compile(r"(?:^|/)FVC2002/Dbs/Db1_[ab]/(\d+_\d+\.tif)$", re.I), "FVC2002_DB1"),
    (re.compile(r"(?:^|/)FVC2004/Dbs/(index_[ab]\.MF[AR])$", re.I), "FVC2004_DB1/official_index"),
    (re.compile(r"(?:^|/)FVC2002/Dbs/(index_[ab]\.MF[AR])$", re.I), "FVC2002_DB1/official_index"),
    (re.compile(r"^(?:[^/]+/)?(README\.txt)$", re.I), "docs_fvc"),
]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def download(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    print(f"baixando {URL}\n  → {dst}")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while block := r.read(1 << 20):
            fh.write(block)
            done += len(block)
            if total and done % (50 << 20) < (1 << 20):
                print(f"  {done / 2**20:.0f}/{total / 2**20:.0f} MB")
    tmp.replace(dst)


def install(zip_path: Path, datasets_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            for rx, dest in RULES:
                m = rx.search(name)
                if m:
                    out = datasets_root / dest / m.group(1)  # nome validado pela regex
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    counts[dest] = counts.get(dest, 0) + 1
                    break
    if "docs_fvc" in counts:
        readme = datasets_root / "docs_fvc" / "README.txt"
        if readme.exists():
            readme.replace(datasets_root / "docs_fvc" / "README_ESM.txt")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="zip já baixado (pula o download)")
    ap.add_argument("--skip-md5", action="store_true")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    zip_path = args.zip or resolve_path("cache") / ZIP_NAME
    if not zip_path.exists():
        download(zip_path)
    if not args.skip_md5:
        got = md5sum(zip_path)
        if got != MD5:
            print(f"ERRO: MD5 {got} ≠ esperado {MD5}", file=sys.stderr)
            return 1
        print("MD5 ok")

    counts = install(zip_path, resolve_path("datasets"))
    for k, v in sorted(counts.items()):
        print(f"  datasets/{k}: {v} arquivos")
    expected = {"FVC2004_DB1": 880, "FVC2002_DB1": 880,
                "FVC2004_DB1/official_index": 4, "FVC2002_DB1/official_index": 4}
    bad = {k: (counts.get(k, 0), v) for k, v in expected.items() if counts.get(k, 0) != v}
    if bad:
        print(f"ERRO: contagens inesperadas {bad}", file=sys.stderr)
        return 1
    print("datasets/ pronto. Próximo passo: python make_protocols.py --verify && python preprocess.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
