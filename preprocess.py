"""Controle de qualidade + pré-processamento de todas as amostras (spec 02).

Gera, para cada base:
  cache/processed/<variante>/<db>/<amostra>.png     imagens 224×224 prontas para a CNN (não versionado)
  cache/processed/<variante>/<db>/params.json       parâmetros usados (rastreabilidade do cache)
  results/quality/<variante>/<db>_quality.csv       medidas de qualidade + FTA por amostra   (REQ-PRE-08)
  results/quality/<variante>/<db>_summary.json      taxa de FTA por split                     (REQ-QUAL-03)
  paper/figures/pipeline_<db>.png                   etapas do pipeline (só variante 'full')   (REQ-PRE-07)

Uso:
    python preprocess.py                                 # todas as bases, variante 'full'
    python preprocess.py --dataset fvc2004_db1
    python preprocess.py --variant no_normalization      # ablação (spec 08)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from fingerprint.data import index_dataset, processed_dir, protocol_dir  # noqa: E402
from fingerprint.plots import plot_pipeline  # noqa: E402
from fingerprint.preprocessing import load_gray, preprocess, save_png  # noqa: E402
from fingerprint.utils import config_hash, load_config, resolve_path, variant_config  # noqa: E402

FIGURE_SAMPLES = 3  # amostras mostradas na figura do pipeline


def split_lookup(name: str, cfg: dict) -> dict[str, str]:
    """amostra → split (train/validation/test), lido de protocols/. Vazio se ainda não gerado."""
    out = {}
    for split in ("train", "validation", "test"):
        p = protocol_dir(name, cfg) / f"{split}.csv"
        if p.exists():
            out.update(dict.fromkeys(pd.read_csv(p)["sample"], split))
    return out


def run_dataset(name: str, cfg: dict, variant: str, write_cache: bool) -> dict:
    t0 = time.perf_counter()
    index = index_dataset(name, cfg)
    splits = split_lookup(name, cfg)
    ds_root = resolve_path(cfg["paths"]["datasets_root"])
    out_dir = processed_dir(name, cfg, variant)
    params = {"preprocessing": cfg["preprocessing"], "quality": cfg["quality"]}
    if write_cache:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "params.json").write_text(
            json.dumps({"hash": config_hash(params), **params}, indent=2, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )

    rows, fig_items = [], []
    for i, r in enumerate(index.itertuples(index=False), 1):
        raw = load_gray(ds_root / r.path_rel)
        want_fig = variant == "full" and len(fig_items) < FIGURE_SAMPLES and r.impression == 1 \
            and splits.get(r.sample) == "train" and r.finger_id % 20 == 1
        res = preprocess(raw, cfg, keep_stages=want_fig)
        if write_cache and res.image is not None:
            save_png(out_dir / (Path(r.sample).stem + ".png"), res.image)
        if want_fig:
            fig_items.append((r.sample, res))
        rows.append({
            "sample": r.sample, "finger_id": r.finger_id, "impression": r.impression, "set": r.set,
            "split": splits.get(r.sample, ""), **res.quality.as_dict(),
            "crop_x0": res.crop_box[0] if res.crop_box else None,
            "crop_y0": res.crop_box[1] if res.crop_box else None,
            "crop_size": res.crop_box[2] if res.crop_box else None,
        })
        if i % 200 == 0:
            print(f"   [{name}] {i}/{len(index)}")

    q = pd.DataFrame(rows)
    qdir = resolve_path(cfg["paths"]["results_root"]) / "quality" / variant
    qdir.mkdir(parents=True, exist_ok=True)
    q.to_csv(qdir / f"{name}_quality.csv", index=False, lineterminator="\n")

    summary = {
        "dataset": name, "variant": variant, "params_hash": config_hash(params),
        "n_samples": int(len(q)), "n_fta": int(q["fta"].sum()),
        "fta_rate": round(float(q["fta"].mean()), 4),
        "fta_by_split": {s: {"n": int(len(g)), "fta": int(g["fta"].sum())} for s, g in q.groupby("split")},
        "fta_reasons": {k: int(v) for k, v in q.loc[q["fta"], "fta_reason"].value_counts().items()},
        "fta_samples": q.loc[q["fta"], "sample"].tolist(),
        "foreground_px": q["foreground_px"].describe().round(1).to_dict(),
        "roi_std": q["roi_std"].describe().round(4).to_dict(),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (qdir / f"{name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    if fig_items:
        fig_path = resolve_path("paper/figures") / f"pipeline_{name}.png"
        plot_pipeline(fig_items, fig_path, title=f"Pipeline de pré-processamento — {name}")
        summary["figure"] = str(fig_path)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dataset", action="append", help="nome da base (repetível); padrão: todas")
    ap.add_argument("--variant", default="full", help="variante de ablation.variants (padrão: full)")
    ap.add_argument("--no-cache", action="store_true", help="só mede qualidade/figuras, sem gravar PNGs")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = variant_config(load_config(args.config), args.variant)
    for name in args.dataset or list(cfg["datasets"]):
        s = run_dataset(name, cfg, args.variant, write_cache=not args.no_cache)
        print(f"[{name}] {s['n_samples']} amostras, FTA = {s['n_fta']} ({s['fta_rate']:.2%}) "
              f"{s['fta_reasons']} — {s['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
