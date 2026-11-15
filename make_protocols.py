"""Gera os protocolos (splits por identidade + pares) de cada base — spec 01.

Uso:
    python make_protocols.py                       # todas as bases do config.yaml
    python make_protocols.py --dataset fvc2004_db1
    python make_protocols.py --verify              # confere hashes com manifest.json (ex.: CSVs recebidos da outra dupla)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fingerprint.data import DatasetLayoutError, index_dataset, protocol_dir, summarize_index  # noqa: E402
from fingerprint.protocol import (  # noqa: E402
    ProtocolError,
    build_protocol,
    protocol_stats,
    render_readme,
    verify_protocol,
    write_manifest,
    write_protocol,
)
from fingerprint.utils import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dataset", action="append", help="nome da base no config (repetível); padrão: todas")
    ap.add_argument("--verify", action="store_true", help="apenas verifica hashes dos CSVs existentes")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # acentos corretos no console do Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    names = args.dataset or list(cfg["datasets"])
    failed = False

    for name in names:
        out_dir = protocol_dir(name, cfg)
        if args.verify:
            problems = verify_protocol(out_dir)
            print(f"[{name}] " + ("OK — todos os hashes conferem" if not problems else "DIVERGÊNCIAS:"))
            for p in problems:
                print(f"   - {p}")
            failed |= bool(problems)
            continue

        try:
            index = index_dataset(name, cfg)
            print(f"[{name}] amostras indexadas: {summarize_index(index)}")
            tables = build_protocol(index, cfg)
        except (DatasetLayoutError, ProtocolError) as exc:
            print(f"[{name}] ERRO: {exc}", file=sys.stderr)
            failed = True
            continue

        manifest = write_protocol(tables, out_dir)
        write_manifest(manifest, out_dir)
        stats = protocol_stats(tables)
        (out_dir / "README.md").write_text(render_readme(name, cfg, stats, manifest), encoding="utf-8", newline="\n")
        for r in stats:
            print(f"   {r}")
        print(f"[{name}] {len(manifest)} arquivos escritos em {out_dir}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
