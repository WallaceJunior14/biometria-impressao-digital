"""Avaliação de verificação 1:1 (specs 04, 05 e 06): threshold na validação → métricas no teste.

Dois modos, SEMPRE nesta ordem (CONST-03):

  1) --split validation   scores da validação → τ = ponto de EER → threshold.json (CONGELADO)
       results/train/<run>/threshold.json
       results/train/<run>/validation/{scores.csv, metrics.json, distributions.png, roc.png, det.png}

  2) --split test | full  LÊ threshold.json (nunca recalcula; aborta se faltar ou se o checkpoint mudou)
       results/<exp>/{scores.csv, metrics.json, roc.png, det.png, distributions.png}
       results/<exp>/impostor_<modo>/...   modos de impostor secundários (ex.: protocolo oficial FVC)

  <exp> padrão: A_<base>_seed<s> (in-domain), C_<origem>_to_<destino>_seed<s> (cross-dataset, spec 06),
                ABL_<variante>_<base>_seed<s> (ablação, spec 08).

Uso:
    python evaluate.py --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt --split validation
    python evaluate.py --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt --split test
    python evaluate.py --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt --dataset fvc2002_db1 --split full
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch  # noqa: E402

from fingerprint.data import read_pairs  # noqa: E402
from fingerprint.engine import embed_split, load_run, save_embeddings, time_inference  # noqa: E402
from fingerprint.evaluation import (  # noqa: E402
    ThresholdError, build_metrics, load_threshold, save_threshold, short_name, write_json,
)
from fingerprint.matching import fta_pairs, score_pairs, split_scores, write_scores  # noqa: E402
from fingerprint.metrics import verification_report  # noqa: E402
from fingerprint.plots import plot_det, plot_distributions, plot_roc  # noqa: E402
from fingerprint.utils import PROJECT_ROOT, hardware_info, load_config, resolve_path  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["validation", "test", "full"])
    ap.add_argument("--dataset", "--target", dest="dataset", default=None,
                    help="base avaliada (padrão: a base de treino do checkpoint)")
    ap.add_argument("--impostor-mode", default=None,
                    help="modo principal (padrão: protocol.impostor_mode_in_domain ou _cross_dataset)")
    ap.add_argument("--threshold", default=None, type=Path, help="padrão: results/train/<run>/threshold.json")
    ap.add_argument("--exp", default=None, help="nome da pasta em results/ (padrão: derivado do checkpoint)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-cpu-timing", action="store_true", help="não medir o tempo de inferência em CPU")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--refreeze", action="store_true",
                    help="validação: sobrescreve um threshold.json já congelado para este checkpoint")
    return ap.parse_args()


def default_exp(train_db: str, target_db: str, variant: str, seed: int, split: str = "test") -> str:
    if target_db != train_db:
        base = f"C_{short_name(train_db)}_to_{short_name(target_db)}"
        if split != "full":
            base = f"{base}_{split}"
        if variant != "full":
            base = f"ABL_{variant}_{base}"
    elif variant == "full":
        base = f"A_{short_name(target_db)}"
    else:
        base = f"ABL_{variant}_{short_name(target_db)}"
    return f"{base}_seed{seed}"


def rel(p: Path) -> str:
    p = Path(p).resolve()
    return p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else p.as_posix()


def figures(out: Path, scores, thr: float, title: str, thr_label: str,
            ref_thr: float | None = None) -> None:
    g, i = split_scores(scores)
    from fingerprint.metrics import fmr_fnmr

    fmr, fnmr = fmr_fnmr(g, i, thr)
    plot_roc([("cosseno", g, i)], out / "roc.png", title=title)
    plot_det([("cosseno", g, i)], out / "det.png", title=title,
             operating_points=[(f"{thr_label} (FMR {100 * fmr:.2f}%, FNMR {100 * fnmr:.2f}%)", fmr, fnmr)])
    plot_distributions(g, i, thr, out / "distributions.png", title=title, threshold_label=thr_label,
                       reference_threshold=ref_thr)


def main() -> int:
    args = parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    model, meta, card, vcfg = load_run(ckpt, cfg, device)
    run, variant, seed = card["run"], card["variant"], int(card["seed"])
    train_db = card["dataset_train"]
    target_db = args.dataset or train_db
    in_domain = target_db == train_db
    pcfg = vcfg["protocol"]
    avail_modes = pcfg["pair_sets"].get(args.split, [])
    default_mode = pcfg["impostor_mode_in_domain"] if (in_domain or args.split == "test") else pcfg["impostor_mode_cross_dataset"]
    if default_mode not in avail_modes and avail_modes:
        default_mode = avail_modes[0]
    mode = args.impostor_mode or default_mode
    run_dir = resolve_path(cfg["paths"]["results_root"]) / "train" / run
    thr_path = args.threshold or (run_dir / cfg["threshold"]["file"])

    # ------------------------------------------------------------------ 1) validação → threshold
    if args.split == "validation":
        if not in_domain:
            print("ERRO: o threshold é definido só na validação da base de origem (REQ-THR-03)", file=sys.stderr)
            return 2
        out = run_dir / "validation"
        threshold = None
        if thr_path.exists() and not args.refreeze:
            try:
                threshold = load_threshold(thr_path, ckpt)  # já congelado: não muda (CONST-03)
                print(f"[{run}] threshold já congelado em {rel(thr_path)} (τ={threshold['value']:.4f}); "
                      "use --refreeze para redefini-lo")
            except ThresholdError:
                threshold = None  # checkpoint mudou → o τ antigo não vale mais
    # ------------------------------------------------------------------ 2) teste / cross: lê o τ congelado
    else:
        try:
            threshold = load_threshold(thr_path, ckpt)  # ANTES de qualquer leitura do teste
        except ThresholdError as e:
            print(f"ERRO: {e}", file=sys.stderr)
            return 2
        out = resolve_path(cfg["paths"]["results_root"]) / (
            args.exp or default_exp(train_db, target_db, variant, seed, args.split)
        )
    out.mkdir(parents=True, exist_ok=True)
    assert not model.training, "modelo deve estar em eval() durante toda a avaliação"
    print(f"[{run}] {target_db}/{args.split} · impostores={mode} · device={device} · "
          f"eval={not model.training} · no_grad=True → {rel(out)}")

    # ------------------------------------------------------------------ embeddings (uma vez por amostra)
    emb, samples, fta, ds = embed_split(model, target_db, args.split, variant, vcfg, device)
    save_embeddings(out / "embeddings.npz", emb, samples, fta, int(card["embedding_dim"]))
    tcfg = cfg["evaluation"]["inference_timing"]
    timing = time_inference(model, ds, device, warmup=int(tcfg["warmup"]), runs=int(tcfg["runs"]))
    timing_cpu = None
    if device.type != "cpu" and not args.no_cpu_timing:
        timing_cpu = time_inference(copy.deepcopy(model).cpu(), ds, torch.device("cpu"),
                                    warmup=int(tcfg["warmup"]), runs=int(tcfg["runs"]))
    hw = hardware_info()
    print(f"[{run}] {len(emb)} embeddings ({len(fta)} FTA) · inferência {timing['mean_ms']:.2f} ms/amostra"
          + (f" ({device}) · {timing_cpu['mean_ms']:.2f} ms (cpu)" if timing_cpu else ""))

    modes = [mode] + [m for m in pcfg["pair_sets"].get(args.split, []) if m != mode]
    for k, m in enumerate(modes):
        pairs = read_pairs(target_db, args.split, vcfg, m)
        scores = score_pairs(pairs, emb)
        fp = fta_pairs(pairs, fta)
        assert len(scores) == fp["n_pairs_protocol"] - fp["n_pairs_fta"], "pares perdidos além dos FTA"
        mdir = out if k == 0 else out / f"impostor_{m}"

        if threshold is None:  # validação, modo principal: o ÚNICO momento em que o τ é escolhido
            g, i = split_scores(scores)
            rep = verification_report(g, i)
            threshold = save_threshold(thr_path, rep["eer_threshold"], ckpt, source_split="validation",
                                       dataset=target_db, impostor_mode=m, report=rep)
            print(f"[{run}] τ = {threshold['value']:.4f} (EER validação {100 * rep['eer']:.2f}%) "
                  f"→ {rel(thr_path)}  [CONGELADO]")

        write_scores(scores, mdir / "scores.csv")
        metrics = build_metrics(
            scores=scores, threshold=threshold, card=card, cfg=cfg, dataset=target_db, split=args.split,
            impostor_mode=m, n_samples=len(samples), n_fta_samples=len(fta), fta_pairs=fp,
            timing=timing, timing_cpu=timing_cpu, hardware=hw,
            extra={"experiment": rel(out), "checkpoint": rel(ckpt), "best_epoch": card.get("best_epoch"),
                   "scenario": "in-domain" if in_domain else "cross-dataset (sem fine-tuning)",
                   "model_eval_mode": not model.training, "grad_enabled": False},
        )
        write_json(mdir / "metrics.json", metrics)
        if not args.no_figures:
            title = (f"treino {short_name(train_db)}" + (f" ({variant})" if variant != "full" else "")
                     + f", seed {seed} → {target_db}/{args.split}, impostores {m}")
            thr_lbl = ("τ = EER validação" if args.split == "validation"
                       else f"τ congelado ({short_name(train_db)} val)")
            ref_thr = None if in_domain else metrics["eer_threshold_own_set"]
            figures(mdir, scores, threshold["value"], title, thr_lbl, ref_thr=ref_thr)
        t1 = metrics["tar_at_far_1"]
        print(f"[{run}] {m:10s} gen={metrics['n_genuine']:5d} imp={metrics['n_impostor']:6d} | "
              f"EER {100 * metrics['eer']:.2f}% AUC {metrics['auc']:.4f} | τ={metrics['threshold']:.4f}: "
              f"FMR {100 * metrics['fmr']:.2f}% FNMR {100 * metrics['fnmr']:.2f}% | "
              f"TAR@FAR1% {'—' if t1 is None else f'{100 * t1:.2f}%'}" + (" ⚠" if metrics["warnings"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
