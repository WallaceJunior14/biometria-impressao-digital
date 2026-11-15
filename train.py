"""Fine-tuning da EfficientNet-B0 com ArcFace na base principal (spec 03).

Usa SÓ protocols/<db>/train.csv para treinar e os pares de validação para escolher a melhor época
(EER de validação). O conjunto de teste nunca é lido aqui (REQ-TRN-08, CONST-03).

Saídas (run = <db>_<variante>_seed<s>):
  checkpoints/<run>/best.pt                    embedder (sem ArcFace) da melhor época — NÃO versionado
  results/train/<run>/history.csv              métricas por época
  results/train/<run>/training_curves.png      curvas de loss / EER
  results/train/<run>/model_card.json          declaração exigida pelo enunciado (§4, §18)

Uso:
    python train.py --seed 42                              # FVC2004 DB1, variante full
    python train.py --seed 42 --variant no_normalization   # ablação
    python train.py --seed 42 --epochs 2 --limit-train-fingers 8 --no-pretrained   # teste rápido (CPU)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from fingerprint.data import processed_dir, read_pairs, read_split  # noqa: E402
from fingerprint.engine import FingerprintImages, embed, score_pairs, split_scores  # noqa: E402
from fingerprint.losses import ArcFaceHead  # noqa: E402
from fingerprint.metrics import verification_report  # noqa: E402
from fingerprint.model import build_model, count_parameters, save_checkpoint  # noqa: E402
from fingerprint.plots import plot_training  # noqa: E402
from fingerprint.utils import (  # noqa: E402
    PROJECT_ROOT, config_hash, hardware_info, load_config, resolve_path, set_seed, variant_config,
)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dataset", default=None, help="base de treino (padrão: a de role=principal)")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="sobrescreve training.epochs")
    ap.add_argument("--device", default=None, help="cuda | cpu (padrão: cuda se disponível)")
    ap.add_argument("--limit-train-fingers", type=int, default=None, help="só para teste rápido")
    ap.add_argument("--no-pretrained", action="store_true", help="só para teste rápido offline")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = variant_config(load_config(args.config), args.variant)
    tcfg, mcfg = cfg["training"], cfg["model"]
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    dataset = args.dataset or next(n for n, d in cfg["datasets"].items() if d["role"] == "principal")
    run = f"{dataset}_{args.variant}_seed{args.seed}"
    ckpt_path = resolve_path(cfg["paths"]["checkpoints_root"]) / run / "best.pt"
    out_dir = resolve_path(cfg["paths"]["results_root"]) / "train" / run
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    print(f"[{run}] device={device} amp={use_amp}")

    # ------------------------------------------------------------------ dados (só treino + validação)
    pdir = processed_dir(dataset, cfg, args.variant)
    train_df = read_split(dataset, "train", cfg)
    if args.limit_train_fingers:
        keep = sorted(train_df["finger_id"].unique())[: args.limit_train_fingers]
        train_df = train_df[train_df["finger_id"].isin(keep)]
    classes = sorted(train_df["finger_id"].unique())
    labels = {f: i for i, f in enumerate(classes)}
    val_df = read_split(dataset, "validation", cfg)
    val_mode = cfg["protocol"]["impostor_mode_in_domain"]
    val_pairs = read_pairs(dataset, "validation", cfg, val_mode)
    assert not set(train_df["finger_id"]) & set(val_df["finger_id"]), "vazamento de identidade treino/validação"

    pcfg = cfg["preprocessing"]
    train_ds = FingerprintImages(train_df, pdir, pcfg, labels=labels, augment_cfg=tcfg["augmentation"])
    val_ds = FingerprintImages(val_df, pdir, pcfg)
    g = torch.Generator().manual_seed(args.seed)
    nw = int(tcfg["num_workers"]) if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, drop_last=True,
                              num_workers=nw, generator=g, pin_memory=device.type == "cuda",
                              persistent_workers=False)
    print(f"[{run}] treino: {len(classes)} dedos / {len(train_ds)} imagens · validação: "
          f"{val_df['finger_id'].nunique()} dedos / {len(val_ds)} imagens / {len(val_pairs)} pares ({val_mode})")

    # ------------------------------------------------------------------ modelo
    model = build_model(cfg, pretrained=False if args.no_pretrained else None).to(device)
    arc = ArcFaceHead(int(mcfg["embedding_dim"]), len(classes),
                      scale=tcfg["arcface"]["scale"], margin=tcfg["arcface"]["margin"]).to(device)
    fz = mcfg["freeze"]
    progressive = fz.get("strategy") == "progressive" and int(fz["frozen_blocks_initial"]) > 0
    if progressive:
        model.freeze(int(fz["frozen_blocks_initial"]))
    frozen_desc_initial = model.frozen_description()

    head_params = list(model.head.parameters()) + list(arc.parameters())
    opt = torch.optim.AdamW([
        {"params": list(model.backbone.parameters()), "lr": float(tcfg["lr_backbone"])},
        {"params": head_params, "lr": float(tcfg["lr_head"])},
    ], weight_decay=float(tcfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(tcfg["epochs"])),
                                                       eta_min=float(tcfg["lr_backbone"]) * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ------------------------------------------------------------------ laço de treino
    history, best = [], {"val_eer": math.inf, "epoch": -1}
    patience, bad = int(tcfg["early_stopping"]["patience"]), 0
    t_start = time.perf_counter()
    for epoch in range(1, int(tcfg["epochs"]) + 1):
        if progressive and epoch == int(fz["unfreeze_at_epoch"]):
            model.unfreeze()
            print(f"[{run}] época {epoch}: backbone inteiro liberado para treino")
        t0 = time.perf_counter()
        model.train(), arc.train()
        losses, accs = [], []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                emb = model(x)
            loss, acc = arc(emb.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item()), accs.append(acc.item())
        sched.step()

        val_emb = embed(model, val_ds, device, batch_size=int(tcfg["eval_batch_size"]), num_workers=nw)
        gen, imp = split_scores(score_pairs(val_pairs, val_emb))
        rep = verification_report(gen, imp)
        row = {
            "epoch": epoch, "unfrozen": not model._frozen,
            "lr_backbone": opt.param_groups[0]["lr"], "lr_head": opt.param_groups[1]["lr"],
            "train_loss": float(np.mean(losses)), "train_acc": float(np.mean(accs)),
            "val_eer": rep["eer"], "val_auc": rep["auc"], "val_d_prime": rep["d_prime"],
            "val_genuine_mean": rep["genuine_mean"], "val_impostor_mean": rep["impostor_mean"],
            "seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        improved = rep["eer"] < best["val_eer"]
        if improved:
            best = {"val_eer": rep["eer"], "val_auc": rep["auc"], "epoch": epoch}
            size_mb = save_checkpoint(ckpt_path, model, {"run": run, "epoch": epoch, "seed": args.seed,
                                                         "variant": args.variant, "dataset": dataset,
                                                         "val_eer": rep["eer"]})
            bad = 0
        else:
            bad += 1
        print(f"[{run}] ép {epoch:3d} | loss {row['train_loss']:.3f} acc {row['train_acc']:.2f} | "
              f"val EER {100 * rep['eer']:.2f}% AUC {rep['auc']:.4f} | {row['seconds']} s" + ("  *" if improved else ""))
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, lineterminator="\n")
        if bad >= patience:
            print(f"[{run}] early stopping: {patience} épocas sem melhora")
            break

    train_seconds = time.perf_counter() - t_start
    hist = pd.DataFrame(history)
    plot_training(hist, out_dir / "training_curves.png", title=f"Treino — {run}")

    # ------------------------------------------------------------------ model card (REQ-MOD-03, CONST-10)
    model.unfreeze()
    params = count_parameters(model)
    card = {
        "run": run, "dataset_train": dataset, "variant": args.variant, "seed": args.seed,
        "architecture": f"{mcfg['backbone']} + Dropout({mcfg['dropout']}) + Linear(→{mcfg['embedding_dim']}) + BatchNorm1d + L2",
        "backbone": mcfg["backbone"],
        "weights_origin": "nenhum (aleatório)" if args.no_pretrained else mcfg["pretrained_source"],
        "pretraining_dataset": "—" if args.no_pretrained else "ImageNet-1k",
        "frozen_layers": {
            "epochs_1_to_%d" % (int(fz["unfreeze_at_epoch"]) - 1): frozen_desc_initial,
            "after": "nenhuma (backbone inteiro treinado)",
        } if progressive else "nenhuma",
        "trained_layers": "backbone EfficientNet-B0 (após descongelamento) + cabeça de embedding; ArcFace só no treino",
        "loss": f"ArcFace (s={tcfg['arcface']['scale']}, m={tcfg['arcface']['margin']})",
        "embedding_dim": int(mcfg["embedding_dim"]),
        "matching": "similaridade de cosseno",
        "n_parameters_inference": params["total"],
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / 1024**2, 2) if ckpt_path.exists() else None,
        "train_classes": len(classes), "train_images": len(train_ds),
        "optimizer": f"AdamW (lr backbone {tcfg['lr_backbone']}, cabeça {tcfg['lr_head']}, wd {tcfg['weight_decay']})",
        "scheduler": tcfg.get("scheduler"), "batch_size": int(tcfg["batch_size"]),
        "epochs_run": int(hist["epoch"].max()), "best_epoch": best["epoch"],
        "best_val_eer": best["val_eer"], "best_val_auc": best.get("val_auc"),
        "validation_pairs": f"validation_pairs_{val_mode}.csv ({len(val_pairs)} pares)",
        "train_time_s": round(train_seconds, 1), "amp": use_amp,
        "hardware": hardware_info(), "git_commit": git_commit(),
        "config_hash": config_hash({k: cfg[k] for k in ("preprocessing", "model", "training")}),
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)) if ckpt_path.is_relative_to(PROJECT_ROOT) else str(ckpt_path),
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"[{run}] fim: melhor época {best['epoch']} — val EER {100 * best['val_eer']:.2f}% · "
          f"{params['total'] / 1e6:.2f} M parâmetros · {card['checkpoint_size_mb']} MB · {train_seconds / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
