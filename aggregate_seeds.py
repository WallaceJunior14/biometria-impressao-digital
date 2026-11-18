"""Agrega as seeds de cada experimento e gera a tabela padronizada (§17, §26; specs 05, 06 e 08).

Procura pastas ``results/<prefixo>_seed<s>/`` (ex.: ``A_fvc2004_seed42``), agrupa por ``<prefixo>``
e por modo de impostor (principal + subpastas ``impostor_<modo>/``) e grava em ``results/summary/``:

  <prefixo>_mean_std.json       média, desvio-padrão (amostral, ddof=1) e valores por seed (REQ-MET-09)
  <prefixo>_roc.png / _det.png  curvas das 3 seeds sobrepostas (legíveis em escala de cinza)
  standard_table.md             tabela padronizada (§26) preenchida + versão LaTeX (REQ-MET-10)
  experiments_table.md          comparação entre todos os experimentos disponíveis (A, C, ablações)

Uso:
    python aggregate_seeds.py
    python aggregate_seeds.py --exp A_fvc2004
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402

from fingerprint.evaluation import now_iso, validate_metrics, write_json  # noqa: E402
from fingerprint.matching import read_scores, split_scores  # noqa: E402
from fingerprint.plots import plot_det, plot_roc  # noqa: E402
from fingerprint.utils import load_config, resolve_path  # noqa: E402

SEED_DIR_RE = re.compile(r"^(?P<prefix>.+)_seed(?P<seed>\d+)$")
NUMERIC_KEYS = (
    "threshold", "eer", "auc", "fmr", "fnmr", "tar_at_far_1", "tar_at_far_01", "fta",
    "d_prime", "genuine_mean", "impostor_mean", "eer_threshold_own_set",
    "tempo_inferencia_ms", "tempo_inferencia_cpu_ms", "tamanho_modelo_mb",
)


def enrich(m: dict) -> dict:
    """Extrai TAR@FAR=0,1% e tempo de CPU para o nível de topo, para entrar na agregação."""
    m = dict(m)
    tar01 = next((t["tar"] for t in m.get("tar_at_far", []) if abs(t["far_target"] - 0.001) < 1e-9), None)
    m["tar_at_far_01"] = tar01
    cpu = m.get("inference_timing_cpu")
    m["tempo_inferencia_cpu_ms"] = float(cpu["mean_ms"]) if isinstance(cpu, dict) and "mean_ms" in cpu else None
    return m


def mean_std(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return {"mean": float(a.mean()), "std": sd, "min": float(a.min()), "max": float(a.max()),
            "values": [float(v) for v in a]}


def aggregate_metrics(items: list[dict]) -> dict:
    """Combina N metrics.json (1 por seed) num bloco com média ± desvio-padrão."""
    items = sorted([enrich(m) for m in items], key=lambda m: int(m["seed"]))
    for m in items:
        validate_metrics(m)
    first = items[0]
    stats = {}
    for k in NUMERIC_KEYS:
        vals = [m[k] for m in items if m.get(k) is not None]
        if vals:
            stats[k] = mean_std(vals)
    return {
        "n_seeds": len(items),
        "seeds": [int(m["seed"]) for m in items],
        "modalidade": first["modalidade"],
        "dataset": first["dataset"],
        "train_dataset": first.get("train_dataset"),
        "variant": first.get("variant", "full"),
        "scenario": first.get("scenario", "in-domain"),
        "cnn": first["cnn"],
        "pre_treinamento": first["pre_treinamento"],
        "n_parametros": int(first["n_parametros"]),
        "dim_embedding": int(first["dim_embedding"]),
        "matching": first["matching"],
        "protocol": first["protocol"],
        "impostor_mode": first["impostor_mode"],
        "n_genuine": int(first["n_genuine"]),
        "n_impostor": int(first["n_impostor"]),
        "threshold_rule": first.get("threshold_rule"),
        "threshold_source": first.get("threshold_source"),
        "hardware": first["hardware"],
        "metrics": stats,
        "by_seed": [
            {
                "seed": int(m["seed"]), "run": m.get("run"), "best_epoch": m.get("best_epoch"),
                **{k: m.get(k) for k in NUMERIC_KEYS if m.get(k) is not None},
            }
            for m in items
        ],
        "warnings": sorted({w for m in items for w in m.get("warnings", [])}),
    }


def fmt_pct(stat: dict | None, decimals: int = 2) -> str:
    if not stat:
        return "—"
    return f"{100 * stat['mean']:.{decimals}f}% ± {100 * stat['std']:.{decimals}f}%"


def fmt_num(stat: dict | None, decimals: int = 4) -> str:
    if not stat:
        return "—"
    return f"{stat['mean']:.{decimals}f} ± {stat['std']:.{decimals}f}"


def hardware_line(hw: dict, cpu_stat: dict | None = None) -> str:
    gpu = hw.get("gpu")
    parts = [f"{gpu} ({hw.get('gpu_memory_gb')} GB, CUDA {hw.get('cuda')})" if gpu else "CPU",
             f"PyTorch {hw.get('torch')}", f"{hw.get('cpu_count')} vCPUs"]
    if cpu_stat:
        parts.append(f"em CPU: {cpu_stat['mean']:.2f} ± {cpu_stat['std']:.2f} ms/amostra")
    return " · ".join(parts)


def standard_table_rows(agg: dict) -> list[tuple[str, str]]:
    """Linhas na ordem exata da §26 do enunciado."""
    s = agg["metrics"]
    hw = agg["hardware"]
    gpu = hw.get("gpu") or "CPU"
    n_p = agg["n_parametros"]
    seeds = ", ".join(str(x) for x in agg["seeds"])
    warn = " *(estimativa instável: poucos impostores)*" if any("1%" in w for w in agg["warnings"]) else ""
    n_imp_s = f"{agg['n_impostor']:,}".replace(",", ".")
    n_p_s = f"{n_p:,}".replace(",", ".")
    return [
        ("Modalidade", agg["modalidade"]),
        ("Dataset", f"{agg['dataset']} ({agg['n_genuine']} pares genuínos, "
                    f"{n_imp_s} impostores — modo `{agg['impostor_mode']}`)"),
        ("CNN", f"`{agg['cnn']}` (EfficientNet-B0)"),
        ("Pré-treinamento", f"{agg['pre_treinamento']} → fine-tuning com ArcFace (s=30, m=0,5) em `{agg['train_dataset']}`"),
        ("Nº de parâmetros", f"{n_p_s} ({n_p / 1e6:.2f} M, inferência sem ArcFace)"),
        ("Dimensão do embedding", f"{agg['dim_embedding']} (L2-normalizado)"),
        ("Matching", "Similaridade de cosseno"),
        ("Threshold", f"{fmt_num(s.get('threshold'), 4)} (definido no EER de `{agg['threshold_source']}` e congelado)"),
        ("EER", fmt_pct(s.get("eer"))),
        ("AUC", fmt_num(s.get("auc"), 4)),
        ("FMR", f"{fmt_pct(s.get('fmr'))} (no threshold congelado)"),
        ("FNMR", f"{fmt_pct(s.get('fnmr'))} (no threshold congelado)"),
        ("TAR@FAR=1%", fmt_pct(s.get("tar_at_far_1")) + warn),
        ("FTA", f"{fmt_pct(s.get('fta'))} (0 / 160 amostras rejeitadas)" if s.get("fta", {}).get("mean", 0) == 0
                else fmt_pct(s.get("fta"))),
        ("Tempo de inferência", f"{s['tempo_inferencia_ms']['mean']:.2f} ± {s['tempo_inferencia_ms']['std']:.2f} "
                                f"ms/amostra ({gpu}, batch 1)"),
        ("Tamanho do modelo", f"{s['tamanho_modelo_mb']['mean']:.2f} MB (`best.pt`, fp32)"),
        ("Hardware", hardware_line(hw, s.get("tempo_inferencia_cpu_ms"))),
        ("Seeds", f"{seeds} (média ± desvio-padrão amostral, n={agg['n_seeds']})"),
    ]


def render_standard_markdown(primary: dict, secondary: dict | None = None) -> str:
    lines = [
        "# Tabela Padronizada de Resultados (§26) — Experimento A",
        "",
        f"> Gerado automaticamente por `aggregate_seeds.py` a partir dos `metrics.json` das seeds "
        f"{', '.join(str(s) for s in primary['seeds'])}.",
        "",
        "## Protocolo principal (`impostor_mode = exhaustive`)",
        "",
        "| Informação | Resultado |",
        "|---|---|",
    ]
    for k, v in standard_table_rows(primary):
        lines.append(f"| **{k}** | {v} |")

    lines += [
        "",
        "### Resultados por seed",
        "",
        "| Seed | Melhor época | Threshold τ (val) | EER teste | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | TAR@FAR=0,1% | d' | Tempo GPU (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in primary["by_seed"]:
        t01 = "—" if r.get("tar_at_far_01") is None else f"{100 * r['tar_at_far_01']:.2f}%"
        lines.append(
            f"| {r['seed']} | {r.get('best_epoch', '—')} | {r['threshold']:.4f} | "
            f"{100 * r['eer']:.2f}% | {r['auc']:.4f} | {100 * r['fmr']:.2f}% | {100 * r['fnmr']:.2f}% | "
            f"{100 * r['tar_at_far_1']:.2f}% | {t01} | {r['d_prime']:.2f} | {r['tempo_inferencia_ms']:.2f} |"
        )
    s = primary["metrics"]
    lines.append(
        f"| **Média ± DP** | — | **{fmt_num(s['threshold'], 4)}** | **{fmt_pct(s['eer'])}** | "
        f"**{fmt_num(s['auc'], 4)}** | **{fmt_pct(s['fmr'])}** | **{fmt_pct(s['fnmr'])}** | "
        f"**{fmt_pct(s.get('tar_at_far_1'))}** | **{fmt_pct(s.get('tar_at_far_01'))}** | "
        f"**{fmt_num(s['d_prime'], 2)}** | **{fmt_num(s['tempo_inferencia_ms'], 2)}** |"
    )

    if secondary:
        s2 = secondary["metrics"]
        lines += [
            "",
            "## Protocolo oficial FVC no mesmo conjunto de teste (`impostor_mode = fvc`)",
            "",
            f"Apenas a 1ª impressão de cada dedo é comparada contra a 1ª dos demais "
            f"({secondary['n_genuine']} pares genuínos e {secondary['n_impostor']} impostores; mesmo τ congelado na validação):",
            "",
            f"- **EER:** {fmt_pct(s2['eer'])} · **AUC:** {fmt_num(s2['auc'], 4)} · "
            f"**FMR (@τ):** {fmt_pct(s2['fmr'])} · **FNMR (@τ):** {fmt_pct(s2['fnmr'])} · "
            f"**TAR@FAR=1%:** {fmt_pct(s2.get('tar_at_far_1'))} *(apenas 1,9 falsas aceitações esperadas em 190 impostores)*.",
        ]
    return "\n".join(lines) + "\n"


def render_latex(agg: dict) -> str:
    """Tabela padronizada em LaTeX para inclusão direta no artigo."""
    esc = lambda t: (t.replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")  # noqa: E731
                     .replace("`", "").replace("**", "").replace("*", ""))
    rows = "\n".join(f"    {esc(k)} & {esc(v)} \\\\" for k, v in standard_table_rows(agg))
    return (
        "\\begin{table}[ht]\n\\centering\n"
        "\\caption{Tabela padronizada de resultados — Experimento A (FVC2004 DB1, 3 seeds).}\n"
        "\\label{tab:padronizada}\n\\begin{tabular}{ll}\n\\hline\n"
        "    \\textbf{Informação} & \\textbf{Resultado} \\\\\n\\hline\n"
        f"{rows}\n\\hline\n\\end{{tabular}}\n\\end{{table}}\n"
    )


def render_experiments_table(groups: dict[str, dict]) -> str:
    lines = [
        "# Resumo de Todos os Experimentos (média ± DP entre seeds)",
        "",
        "| Experimento | Variante | Base / Split | Impostores | Seeds | Threshold τ | EER | AUC | FMR (@τ) | FNMR (@τ) | TAR@FAR=1% | d' |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for exp, modes in sorted(groups.items()):
        for mode_key, agg in modes.items():
            s = agg["metrics"]
            lines.append(
                f"| `{exp}` | `{agg['variant']}` | `{agg['dataset']}` | `{agg['impostor_mode']}` | "
                f"{agg['n_seeds']} | {fmt_num(s['threshold'], 4)} | {fmt_pct(s['eer'])} | "
                f"{fmt_num(s['auc'], 4)} | {fmt_pct(s['fmr'])} | {fmt_pct(s['fnmr'])} | "
                f"{fmt_pct(s.get('tar_at_far_1'))} | {fmt_num(s.get('d_prime'), 2)} |"
            )
    return "\n".join(lines) + "\n"


def discover_groups(results_root: Path, only: str | None = None) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for d in sorted(results_root.iterdir()):
        if not d.is_dir():
            continue
        m = SEED_DIR_RE.match(d.name)
        if not m or not (d / "metrics.json").exists():
            continue
        prefix = m.group("prefix")
        if only and prefix != only:
            continue
        groups.setdefault(prefix, []).append(d)
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--exp", default=None, help="agregar só este prefixo (ex.: A_fvc2004)")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    results_root = resolve_path(cfg["paths"]["results_root"])
    summary_dir = results_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    groups = discover_groups(results_root, args.exp)
    if not groups:
        print(f"ERRO: nenhum experimento results/<exp>_seed*/metrics.json encontrado em {results_root}",
              file=sys.stderr)
        return 1

    all_summaries: dict[str, dict] = {}
    for prefix, dirs in groups.items():
        primary_items = [json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in dirs]
        modes = {"primary": aggregate_metrics(primary_items)}

        # Modos de impostor secundários (ex.: impostor_fvc/)
        sub_names = sorted({p.name for d in dirs for p in d.glob("impostor_*") if (p / "metrics.json").exists()})
        for sub in sub_names:
            sub_items = [json.loads((d / sub / "metrics.json").read_text(encoding="utf-8"))
                         for d in dirs if (d / sub / "metrics.json").exists()]
            if sub_items:
                modes[sub.removeprefix("impostor_")] = aggregate_metrics(sub_items)

        # Curvas das seeds sobrepostas
        curves = []
        for d in sorted(dirs, key=lambda p: int(SEED_DIR_RE.match(p.name).group("seed"))):
            seed = SEED_DIR_RE.match(d.name).group("seed")
            g, i = split_scores(read_scores(d / "scores.csv"))
            curves.append((f"seed {seed}", g, i))
        title = f"{prefix} — {modes['primary']['dataset']} (impostores: {modes['primary']['impostor_mode']})"
        plot_roc(curves, summary_dir / f"{prefix}_roc.png", title=title)
        plot_det(curves, summary_dir / f"{prefix}_det.png", title=title)

        payload = {"experiment": prefix, "timestamp": now_iso(), **modes["primary"],
                   "secondary_modes": {k: v for k, v in modes.items() if k != "primary"}}
        write_json(summary_dir / f"{prefix}_mean_std.json", payload)
        all_summaries[prefix] = modes
        s = modes["primary"]["metrics"]
        print(f"[{prefix}] {modes['primary']['n_seeds']} seeds ({modes['primary']['impostor_mode']}) | "
              f"EER {fmt_pct(s['eer'])} | AUC {fmt_num(s['auc'], 4)} | "
              f"FMR {fmt_pct(s['fmr'])} | FNMR {fmt_pct(s['fnmr'])} | "
              f"TAR@FAR1% {fmt_pct(s.get('tar_at_far_1'))}")

    # Tabela padronizada (§26): usa o Experimento A na base principal, ou o primeiro disponível
    principal = next(n for n, d in cfg["datasets"].items() if d["role"] == "principal").split("_")[0]
    exp_a = all_summaries.get(f"A_{principal}") or next(iter(all_summaries.values()))
    sec = next((v for k, v in exp_a.items() if k != "primary"), None)
    (summary_dir / "standard_table.md").write_text(
        render_standard_markdown(exp_a["primary"], sec), encoding="utf-8", newline="\n"
    )
    (summary_dir / "standard_table.tex").write_text(
        render_latex(exp_a["primary"]), encoding="utf-8", newline="\n"
    )
    (summary_dir / "experiments_table.md").write_text(
        render_experiments_table(all_summaries), encoding="utf-8", newline="\n"
    )
    print(f"tabelas gravadas em {summary_dir.relative_to(resolve_path('.')).as_posix()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
