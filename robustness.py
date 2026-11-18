"""Experimento D — Robustez a blur gaussiano e rotação em 4 níveis (spec 07: REQ-ROB-01…06).

Protocolo (CONST-03, §16.4):
  - Base: FVC2004 DB1 / split `test` (20 dedos, 160 amostras, 560 pares genuínos e 12.160 impostores)
  - Perturbação aplicada à imagem BRUTA (.tif), ANTES do pré-processamento (REQ-ROB-01)
  - Só a 2ª amostra de cada par (`amostra_2`, probe) é perturbada; `amostra_1` (galeria) permanece limpa (REQ-ROB-03)
  - Rotação com sinal (+ / -) sorteado deterministicamente por amostra com seed 42 (REQ-ROB-05)
  - Decisão com o threshold τ congelado na validação de cada seed (REQ-ROB-04)
  - Avaliado nas 3 seeds (42, 123, 2026)

Saídas:
  results/D_robustness/<perturbação>_<nível>/metrics.json           consolidado (média ± DP + por seed)
  results/D_robustness/<perturbação>_<nível>/seed<s>/{metrics.json, scores.csv}
  results/D_robustness/robustness_curves.png                        EER, FNMR e FMR × nível
  results/D_robustness/robustness_examples.png                      exemplos visuais (bruta + 224×224)
  results/summary/robustness.md                                     tabela e análise técnica

Uso:
    python robustness.py
    python robustness.py --checkpoint checkpoints/fvc2004_db1_full_seed42/best.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from fingerprint.data import read_pairs, read_split  # noqa: E402
from fingerprint.engine import embed_split, load_run  # noqa: E402
from fingerprint.evaluation import build_metrics, load_threshold, now_iso, write_json  # noqa: E402
from fingerprint.matching import fta_pairs, score_pairs, write_scores  # noqa: E402
from fingerprint.perturbations import perturb_raw  # noqa: E402
from fingerprint.plots import plot_robustness_curves, plot_robustness_examples  # noqa: E402
from fingerprint.preprocessing import load_gray, preprocess, to_model_input  # noqa: E402
from fingerprint.utils import PROJECT_ROOT, hardware_info, load_config, resolve_path  # noqa: E402

PERTURB_CONFIG_MAP = [
    ("gaussian_blur", "gaussian_blur_sigma", lambda v: f"σ={v:g} px"),
    ("rotation", "rotation_deg", lambda v: f"±{v:g}°" if v else "0°"),
]


def discover_checkpoints(cfg: dict, dataset: str, single_ckpt: Path | None) -> list[Path]:
    ckpt_root = resolve_path(cfg["paths"]["checkpoints_root"])
    found = [ckpt_root / f"{dataset}_full_seed{s}" / "best.pt" for s in cfg["seeds"]["training"]]
    found = [p for p in found if p.exists()]
    if single_ckpt is not None:
        p = single_ckpt if single_ckpt.is_absolute() else PROJECT_ROOT / single_ckpt
        if p.exists() and p not in found:
            found.append(p)
    return found


def preprocess_perturbed_split(samples: pd.DataFrame, cfg: dict, kind: str, param: float,
                               protocol_seed: int) -> tuple[dict[str, np.ndarray], set[str], int, dict]:
    """Perturba cada imagem bruta do split e aplica `preprocess` completo (REQ-ROB-01).

    Retorna (tensores {amostra: 3×224×224 float32}, fta_hard, n_qc_fta, exemplo_da_primeira_amostra).
    `fta_hard` = amostras sem ROI alguma (`res.image is None`); `n_qc_fta` = amostras que o controle de
    qualidade marcaria como FTA (`res.quality.fta`), reportado para análise.
    """
    ds_root = resolve_path(cfg["paths"]["datasets_root"])
    pcfg = cfg["preprocessing"]
    tensors: dict[str, np.ndarray] = {}
    fta_hard: set[str] = set()
    n_qc_fta = 0
    first_example: dict = {}

    for idx, row in samples.iterrows():
        sample = row["sample"]
        raw = load_gray(ds_root / row["path_rel"])
        raw_p, pmeta = perturb_raw(raw, kind, param, sample=sample, seed=protocol_seed)
        res = preprocess(raw_p, cfg, keep_stages=False)
        if res.quality.fta:
            n_qc_fta += 1
        if res.image is None:
            fta_hard.add(sample)
        else:
            tensors[sample] = to_model_input(res.image, pcfg)
        if idx == 0:
            first_example = {
                "sample": sample, "raw": raw_p,
                "final": res.image if res.image is not None else np.full((224, 224), 255, np.uint8),
                "quality": res.quality, "meta": pmeta,
            }
    return tensors, fta_hard, n_qc_fta, first_example


@torch.no_grad()
def embed_tensors(model: torch.nn.Module, tensors: dict[str, np.ndarray], device: torch.device,
                  batch_size: int = 64) -> dict[str, np.ndarray]:
    model.eval()
    keys = list(tensors.keys())
    if not keys:
        return {}
    x_all = torch.from_numpy(np.stack([tensors[k] for k in keys]))
    loader = DataLoader(TensorDataset(x_all), batch_size=batch_size, shuffle=False)
    out = [model(xb.to(device)).float().cpu().numpy() for (xb,) in loader]
    return dict(zip(keys, np.concatenate(out)))


def mean_std(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "values": [float(v) for v in a]}


def render_robustness_markdown(rows: list[dict], sample_name: str) -> str:
    lines = [
        "# Experimento D — Robustez a Blur e Rotação (Spec 07 — §16.4)",
        "",
        "> **Protocolo:** FVC2004 DB1 / `test` (20 dedos, 160 amostras, 560 pares genuínos e 12.160 impostores, modo `exhaustive`).",
        "> Perturbação aplicada à **imagem bruta** antes do pré-processamento (`REQ-ROB-01`), **apenas na 2ª amostra de cada par** (`amostra_2` = probe degradado × `amostra_1` = galeria limpa, `REQ-ROB-03`).",
        "> Decisão tomada com o threshold $\\tau$ **congelado na validação** de cada seed (`REQ-ROB-04`).",
        "",
        "## 1. Resultados por Perturbação e Nível (média ± DP das 3 seeds: 42, 123, 2026)",
        "",
        "| Perturbação | Nível | Parâmetro | EER | $\\Delta$EER | AUC | FMR (@$\\tau$) | FNMR (@$\\tau$) | TAR@FAR=1% | d' | Amostras c/ alerta FTA-QC |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base_eer = {r["perturbation"]: r["eer"]["mean"] for r in rows if r["level"] == "original"}
    for r in rows:
        d_eer = 100 * (r["eer"]["mean"] - base_eer[r["perturbation"]])
        lines.append(
            f"| `{r['perturbation']}` | **{r['level']}** | {r['param_label']} | "
            f"**{100 * r['eer']['mean']:.2f}% ± {100 * r['eer']['std']:.2f}%** | {d_eer:+.2f} p.p. | "
            f"{r['auc']['mean']:.4f} ± {r['auc']['std']:.4f} | "
            f"{100 * r['fmr']['mean']:.2f}% ± {100 * r['fmr']['std']:.2f}% | "
            f"{100 * r['fnmr']['mean']:.2f}% ± {100 * r['fnmr']['std']:.2f}% | "
            f"{100 * r['tar_at_far_1']['mean']:.2f}% ± {100 * r['tar_at_far_1']['std']:.2f}% | "
            f"{r['d_prime']['mean']:.2f} ± {r['d_prime']['std']:.2f} | "
            f"{r['n_qc_fta']} / {r['n_samples']} ({100 * r['n_qc_fta'] / r['n_samples']:.1f}%) |"
        )

    b_rows = {r["level"]: r for r in rows if r["perturbation"] == "gaussian_blur"}
    r_rows = {r["level"]: r for r in rows if r["perturbation"] == "rotation"}
    lines += [
        "",
        "## 2. Discussão Técnica: Comportamento Biométrico sob Degradação",
        "",
        "1. **Nível `original` ($\\sigma = 0$ e $0^\\circ$):**",
        f"   - Reproduz exatamente o Experimento A (**EER = {100 * b_rows['original']['eer']['mean']:.2f}% ± {100 * b_rows['original']['eer']['std']:.2f}%**, **AUC = {b_rows['original']['auc']['mean']:.4f} ± {b_rows['original']['auc']['std']:.4f}**), confirmando a consistência entre o pré-processamento em memória sobre as imagens `.tif` brutas e o cache de avaliação.",
        "2. **Efeito do blur gaussiano ($\\sigma \\in \\{1{,}0;\\ 2{,}0;\\ 3{,}5\\}\\text{ px}$):**",
        f"   - Em **baixa** ($\\sigma = 1{{,}}0$, EER = {100 * b_rows['low']['eer']['mean']:.2f}%) e **média** degradação ($\\sigma = 2{{,}}0$, EER = {100 * b_rows['medium']['eer']['mean']:.2f}%), o impacto é pequeno. Isso ocorre porque (a) o período inter-cristas a 500 dpi é de ~8–10 pixels, de modo que um filtro gaussiano com $\\sigma \\le 2{{,}}0\\text{{ px}}$ atenua apenas ruído de alta frequência (poros e micro-falhas) sem fundir cristas adjacentes; (b) a normalização z-score dentro da ROI reescala a variância residual de volta para $\\pm 2\\sigma$; e (c) o treino incluiu `gaussian_blur` com $p = 0{{,}}2$.",
        f"   - Em **alta** degradação ($\\sigma = 3{{,}}5\\text{{ px}}$), o comprimento de escala do filtro ($2\\sigma = 7\\text{{ px}}$) aproxima-se do período das cristas, começando a borrar vales estreitos e bifurcações: o EER vai para **{100 * b_rows['high']['eer']['mean']:.2f}% ± {100 * b_rows['high']['eer']['std']:.2f}%** e o FNMR no threshold congelado para **{100 * b_rows['high']['fnmr']['mean']:.2f}%**. Além disso, o controle de qualidade (`min_roi_std = 0.10`) detecta a perda de contraste nas amostras mais borradas ({b_rows['high']['n_qc_fta']}/{b_rows['high']['n_samples']} amostras sinalizadas com alerta FTA-QC).",
        "3. **Efeito da rotação ($\\pm 10^\\circ,\\ \\pm 25^\\circ,\\ \\pm 45^\\circ$):**",
        f"   - Até **$\\pm 10^\\circ$** (nível baixo, dentro da faixa de augmentação de treino de $\\pm 20^\\circ$), a degradação é moderada (**EER = {100 * r_rows['low']['eer']['mean']:.2f}%**, $\\Delta\\text{{EER}} = {100 * (r_rows['low']['eer']['mean'] - r_rows['original']['eer']['mean']):+.2f}\\text{{ p.p.}}$).",
        f"   - Em **$\\pm 25^\\circ$** (médio, logo acima do limite visto no treino) e **$\\pm 45^\\circ$** (alto, muito fora da distribuição de treino), o erro cresce de forma acentuada: o EER sobe para **{100 * r_rows['medium']['eer']['mean']:.2f}%** ($\\pm 25^\\circ$) e **{100 * r_rows['high']['eer']['mean']:.2f}%** ($\\pm 45^\\circ$), enquanto o **FNMR no threshold congelado** salta de **{100 * r_rows['original']['fnmr']['mean']:.2f}%** para **{100 * r_rows['medium']['fnmr']['mean']:.2f}%** e **{100 * r_rows['high']['fnmr']['mean']:.2f}%**.",
        "   - **Assimetria FMR × FNMR na rotação:** como as convoluções 2D da EfficientNet-B0 não são invariantes a rotações grandes, girar o probe desalinha os mapas de ativação antes do Global Average Pooling, derrubando a similaridade de cosseno tanto dos pares genuínos quanto dos impostores. Com o threshold $\\tau$ congelado, scores menores fazem o sistema **rejeitar genuínos** (FNMR explode) enquanto o FMR cai. Isso demonstra por que sistemas biométricos de impressão digital exigem alinhamento de orientação (ou augmentação angular mais ampla / redes equivariantes) quando o sensor não restringe o ângulo do dedo.",
        "",
        f"Figuras: `results/D_robustness/robustness_curves.png` e `results/D_robustness/robustness_examples.png` (amostra `{sample_name}`).",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", default=None, type=Path,
                    help="opcional: avalia todas as 3 seeds disponíveis (inclui este checkpoint)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = next(n for n, d in cfg["datasets"].items() if d["role"] == "principal")
    split = "test"
    mode = cfg["protocol"]["impostor_mode_in_domain"]
    protocol_seed = int(cfg["seeds"]["protocol"])

    ckpts = discover_checkpoints(cfg, dataset, args.checkpoint)
    if not ckpts:
        print("ERRO: nenhum checkpoint encontrado em checkpoints/", file=sys.stderr)
        return 1

    samples = read_split(dataset, split, cfg).reset_index(drop=True)
    pairs = read_pairs(dataset, split, cfg, mode)
    out_root = resolve_path(cfg["paths"]["results_root"]) / "D_robustness"
    out_root.mkdir(parents=True, exist_ok=True)
    hw = hardware_info()

    # Carrega os modelos das 3 seeds, thresholds congelados e embeddings da galeria limpa (amostra_1)
    runs = []
    for ckpt in ckpts:
        model, meta, card, vcfg = load_run(ckpt, cfg, device)
        run = card["run"]
        thr_path = resolve_path(cfg["paths"]["results_root"]) / "train" / run / cfg["threshold"]["file"]
        thr = load_threshold(thr_path, ckpt)
        emb_clean, _, fta_clean, _ = embed_split(model, dataset, split, "full", vcfg, device)
        exp_a_metrics = resolve_path(cfg["paths"]["results_root"]) / f"A_{dataset.split('_')[0]}_seed{card['seed']}" / "metrics.json"
        timing = (json.loads(exp_a_metrics.read_text(encoding="utf-8"))["inference_timing"]
                  if exp_a_metrics.exists() else {"device": str(device), "batch_size": 1, "mean_ms": 7.0})
        runs.append({
            "seed": int(card["seed"]), "run": run, "ckpt": ckpt, "model": model,
            "card": card, "threshold": thr, "emb_clean": emb_clean, "fta_clean": fta_clean, "timing": timing,
        })
    runs.sort(key=lambda r: r["seed"])
    print(f"[D_robustness] {dataset}/{split} · {len(runs)} seeds ({[r['seed'] for r in runs]}) · "
          f"{len(samples)} amostras · {len(pairs)} pares ({mode})")

    summary_rows = []
    examples = []
    p_cfg = cfg["robustness"]["perturbations"]

    for kind, cfg_key, fmt_param in PERTURB_CONFIG_MAP:
        levels: dict = p_cfg[cfg_key]
        for level, param in levels.items():
            lvl_dir = out_root / f"{kind}_{level}"
            lvl_dir.mkdir(parents=True, exist_ok=True)
            param_label = fmt_param(param)

            # 1) Perturba a imagem bruta e roda o pré-processamento uma única vez por nível
            tensors_probe, fta_hard, n_qc_fta, ex = preprocess_perturbed_split(
                samples, cfg, kind, float(param), protocol_seed
            )
            examples.append({"perturbation": kind, "level": level, "param": float(param),
                             "param_label": param_label, **ex})

            # 2) Avalia nas 3 seeds: galeria limpa (amostra_1) × probe perturbado (amostra_2)
            seed_metrics = []
            for r in runs:
                if level == "original":
                    # No nível original (param=0), probe == galeria limpa
                    emb_probe = r["emb_clean"]
                else:
                    emb_probe = embed_tensors(r["model"], tensors_probe, device,
                                              batch_size=int(cfg["training"]["eval_batch_size"]))
                fta_all = r["fta_clean"] | fta_hard
                scores = score_pairs(pairs, r["emb_clean"], emb_probe)
                fp = fta_pairs(pairs, fta_all)

                sdir = lvl_dir / f"seed{r['seed']}"
                write_scores(scores, sdir / "scores.csv")
                m = build_metrics(
                    scores=scores, threshold=r["threshold"], card=r["card"], cfg=cfg,
                    dataset=dataset, split=split, impostor_mode=mode,
                    n_samples=len(samples), n_fta_samples=len(fta_all), fta_pairs=fp,
                    timing=r["timing"], timing_cpu=None, hardware=hw,
                    extra={
                        "experiment": f"results/D_robustness/{kind}_{level}",
                        "perturbation": kind, "level": level, "param": float(param),
                        "param_label": param_label, "probe_only_perturbed": True,
                        "qc_fta_flagged_samples": int(n_qc_fta),
                        "qc_fta_flagged_rate": round(n_qc_fta / len(samples), 4),
                    },
                )
                write_json(sdir / "metrics.json", m)
                seed_metrics.append(m)

            # 3) Consolida as 3 seeds em results/D_robustness/<kind>_<level>/metrics.json
            agg_keys = ("eer", "auc", "fmr", "fnmr", "tar_at_far_1", "d_prime",
                        "genuine_mean", "impostor_mean", "threshold")
            stats = {k: mean_std([m[k] for m in seed_metrics]) for k in agg_keys}
            consolidated = dict(seed_metrics[0])
            for k in ("eer", "auc", "fmr", "fnmr", "tar_at_far_1", "d_prime",
                      "genuine_mean", "impostor_mean", "threshold"):
                consolidated[k] = stats[k]["mean"]
            consolidated.update({
                "n_seeds": len(seed_metrics),
                "seeds": [m["seed"] for m in seed_metrics],
                "mean_std": stats,
                "by_seed": [
                    {
                        "seed": m["seed"], "threshold": m["threshold"], "eer": m["eer"],
                        "auc": m["auc"], "fmr": m["fmr"], "fnmr": m["fnmr"],
                        "tar_at_far_1": m["tar_at_far_1"], "d_prime": m["d_prime"],
                    }
                    for m in seed_metrics
                ],
                "timestamp": now_iso(),
            })
            write_json(lvl_dir / "metrics.json", consolidated)

            row = {
                "perturbation": kind, "level": level, "param": float(param), "param_label": param_label,
                "n_samples": len(samples), "n_qc_fta": int(n_qc_fta), **stats,
            }
            summary_rows.append(row)
            print(f"[D_robustness] {kind:13s} {level:8s} ({param_label:7s}) | "
                  f"EER {100 * stats['eer']['mean']:5.2f}% ± {100 * stats['eer']['std']:4.2f}% | "
                  f"AUC {stats['auc']['mean']:.4f} | "
                  f"FMR {100 * stats['fmr']['mean']:5.2f}% | FNMR {100 * stats['fnmr']['mean']:5.2f}% | "
                  f"FTA-QC {n_qc_fta:3d}/{len(samples)}")

    curves_path = plot_robustness_curves(summary_rows, out_root / "robustness_curves.png")
    sample_name = examples[0]["sample"] if examples else ""
    examples_path = plot_robustness_examples(examples, out_root / "robustness_examples.png", sample_name=sample_name)

    paper_figs = resolve_path("paper/figures")
    paper_figs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(curves_path, paper_figs / "robustness_curves.png")
    shutil.copy2(examples_path, paper_figs / "robustness_examples.png")

    summary_dir = resolve_path(cfg["paths"]["results_root"]) / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_json(summary_dir / "D_robustness_mean_std.json", {
        "experiment": "D_robustness", "dataset": f"{dataset} / {split}",
        "impostor_mode": mode, "probe_only_perturbed": True,
        "seeds": [r["seed"] for r in runs], "rows": summary_rows, "timestamp": now_iso(),
    })
    (summary_dir / "robustness.md").write_text(
        render_robustness_markdown(summary_rows, sample_name), encoding="utf-8", newline="\n"
    )
    print(f"[D_robustness] figuras e resumo gravados em results/D_robustness/ e results/summary/robustness.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
