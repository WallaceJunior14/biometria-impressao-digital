"""Extrai os embeddings de um split e mede o tempo de inferência (spec 04: REQ-EMB-01, REQ-EMB-02).

O evaluate.py já faz isso internamente; este script serve para gerar só os embeddings (ex.: para
análise de erros ou para a outra dupla) sem calcular métricas.

Saídas (padrão: results/embeddings/<run>/):
  <db>_<split>.npz            sample_ids, embeddings float32 N×256 (NaN nas amostras FTA), fta_mask   (não versionado)
  <db>_<split>_timing.json    tempo médio por amostra (batch 1, com aquecimento) + hardware

Uso:
    python extract_embeddings.py --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt --split test
    python extract_embeddings.py --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt --dataset fvc2002_db1 --split full
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch  # noqa: E402

from fingerprint.engine import embed_split, load_run, save_embeddings, time_inference  # noqa: E402
from fingerprint.evaluation import now_iso, write_json  # noqa: E402
from fingerprint.utils import PROJECT_ROOT, hardware_info, load_config, resolve_path  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--dataset", default=None, help="padrão: base de treino do checkpoint")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test", "full"])
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    model, meta, card, vcfg = load_run(ckpt, cfg, device)
    dataset = args.dataset or card["dataset_train"]
    out = args.out or resolve_path(cfg["paths"]["results_root"]) / "embeddings" / card["run"]

    emb, samples, fta, ds = embed_split(model, dataset, args.split, card["variant"], vcfg, device)
    npz = save_embeddings(out / f"{dataset}_{args.split}.npz", emb, samples, fta, int(card["embedding_dim"]))

    tcfg = cfg["evaluation"]["inference_timing"]
    timing = {"device": time_inference(model, ds, device, warmup=int(tcfg["warmup"]), runs=int(tcfg["runs"]))}
    if device.type != "cpu":
        timing["cpu"] = time_inference(copy.deepcopy(model).cpu(), ds, torch.device("cpu"),
                                       warmup=int(tcfg["warmup"]), runs=int(tcfg["runs"]))
    write_json(out / f"{dataset}_{args.split}_timing.json", {
        "run": card["run"], "dataset": dataset, "split": args.split, "n_samples": len(samples),
        "n_embeddings": len(emb), "n_fta": len(fta), "timing": timing, "hardware": hardware_info(),
        "measures": "só a CNN (tensor pré-processado 3×224×224 → embedding), batch 1, fp32",
        "timestamp": now_iso(),
    })
    print(f"[{card['run']}] {dataset}/{args.split}: {len(emb)} embeddings ({len(fta)} FTA) → {npz} · "
          + " · ".join(f"{k} {v['mean_ms']:.2f} ms/amostra" for k, v in timing.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
