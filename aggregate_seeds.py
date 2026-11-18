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


def render_cross_matrix(groups: dict[str, dict]) -> str | None:
    """REQ-CROSS-03, REQ-CROSS-06: matriz 2×2 (Experimentos B e C) + análise de ΔEER e deslocamento de τ."""
    a04 = groups.get("A_fvc2004", {})
    c_full = groups.get("C_fvc2004_to_fvc2002", {}).get("primary")
    c_test = groups.get("C_fvc2004_to_fvc2002_test", {})
    if not a04 or not c_full:
        return None
    a04_ex = a04["primary"]
    a04_fvc = a04.get("fvc", a04_ex)
    c_test_ex = c_test.get("primary")
    c_test_fvc = c_test.get("fvc")

    def cell(agg: dict | None, tag: str) -> str:
        if not agg:
            return "—"
        s = agg["metrics"]
        return f"EER **{fmt_pct(s['eer'])}** · AUC **{fmt_num(s['auc'], 4)}** ({tag})"

    # Caso opcional REQ-CROSS-05 (EfficientNet-B0 treinada na FVC2002 e avaliada na FVC2004)
    a02 = groups.get("A_fvc2002", {})
    c02_full = groups.get("C_fvc2002_to_fvc2004", {}).get("primary")
    c02_test = groups.get("C_fvc2002_to_fvc2004_test", {}).get("primary")

    s_a = a04_ex["metrics"]
    s_cf = c_full["metrics"]
    d_eer_full = 100 * (s_cf["eer"]["mean"] - s_a["eer"]["mean"])
    d_eer_fvc = 100 * (s_cf["eer"]["mean"] - a04_fvc["metrics"]["eer"]["mean"])

    lines = [
        "# Experimentos B e C — Avaliação Cross-Dataset e Matriz 2×2 (Spec 06)",
        "",
        "> Modelo treinado na **FVC2004 DB1** (EfficientNet-B0 + ArcFace), **congelado** (`model.eval()`, `torch.no_grad()`, sem fine-tuning e sem recalcular parâmetros do pré-processamento ou o threshold $\\tau$) e avaliado diretamente na **FVC2002 DB1**.",
        "",
        "## 1. Matriz 2 CNNs × 2 Datasets (REQ-CROSS-06 — §16.2)",
        "",
        "| Equipe / CNN (origem do treino) | FVC2004 DB1 (CrossMatch V300) | FVC2002 DB1 (Identix TouchView II) |",
        "|---|---|---|",
        f"| **Dupla 4 — EfficientNet-B0 + ArcFace** *(treino: FVC2004 DB1, 3 seeds)* | "
        f"**In-domain (`test`, 20 dedos):**<br>{cell(a04_ex, 'exhaustive')}<br>{cell(a04_fvc, 'fvc oficial')} | "
        f"**Cross-dataset (`full` set A, 100 dedos):**<br>{cell(c_full, 'fvc oficial, 7.750 pares')}"
        + (f"<br>**Cross-dataset (`test`, 20 dedos):**<br>{cell(c_test_ex, 'exhaustive')}<br>{cell(c_test_fvc, 'fvc oficial')}"
           if c_test_ex else "") + " |",
    ]
    if a02:
        a02_ex = a02["primary"]
        a02_fvc = a02.get("fvc")
        lines.append(
            f"| **Dupla 4 — EfficientNet-B0 + ArcFace** *(treino: FVC2002 DB1, REQ-CROSS-05)* | "
            f"**Cross-dataset:**<br>{cell(c02_full, 'full fvc oficial')}"
            + (f"<br>{cell(c02_test, 'test exhaustive')}" if c02_test else "") + " | "
            f"**In-domain (`test`, 20 dedos):**<br>{cell(a02_ex, 'exhaustive')}"
            + (f"<br>{cell(a02_fvc, 'fvc oficial')}" if a02_fvc else "") + " |"
        )
    lines += [
        "| **Dupla 3 — CNN parceira** *(treino: FVC2002 DB1)* | *A preencher com o `metrics.json` da Dupla 3 (cross-dataset FVC2002 → FVC2004)* | *A preencher com o `metrics.json` da Dupla 3 (in-domain FVC2002 `test`)* |",
        "",
        "## 2. Dois Cenários de Decisão: $\\tau$ Congelado da Origem vs. EER de Referência (REQ-CROSS-03)",
        "",
        "| Conjunto / Protocolo | Pares (gen / imp) | $\\tau_{\\text{origem}}$ (FVC2004 val) | FMR (@$\\tau_{\\text{origem}}$) | FNMR (@$\\tau_{\\text{origem}}$) | $\\tau_{\\text{EER destino}}$ *(só ref.)* | EER destino | AUC | TAR@FAR=1% | $\\Delta$EER vs. FVC2004 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **FVC2004 DB1 / `test`** *(in-domain, `exhaustive`)* | 560 / 12.160 | {fmt_num(s_a['threshold'], 4)} | {fmt_pct(s_a['fmr'])} | {fmt_pct(s_a['fnmr'])} | {fmt_num(s_a['eer_threshold_own_set'], 4)} | **{fmt_pct(s_a['eer'])}** | **{fmt_num(s_a['auc'], 4)}** | {fmt_pct(s_a.get('tar_at_far_1'))} | ref. (0,00 p.p.) |",
        f"| **FVC2004 DB1 / `test`** *(in-domain, `fvc`)* | 560 / 190 | {fmt_num(a04_fvc['metrics']['threshold'], 4)} | {fmt_pct(a04_fvc['metrics']['fmr'])} | {fmt_pct(a04_fvc['metrics']['fnmr'])} | {fmt_num(a04_fvc['metrics']['eer_threshold_own_set'], 4)} | **{fmt_pct(a04_fvc['metrics']['eer'])}** | **{fmt_num(a04_fvc['metrics']['auc'], 4)}** | {fmt_pct(a04_fvc['metrics'].get('tar_at_far_1'))} | ref. `fvc` (0,00 p.p.) |",
        f"| **FVC2002 DB1 / `full`** *(cross-dataset, `fvc` oficial)* | 2.800 / 4.950 | {fmt_num(s_cf['threshold'], 4)} | {fmt_pct(s_cf['fmr'])} | {fmt_pct(s_cf['fnmr'])} | {fmt_num(s_cf['eer_threshold_own_set'], 4)} | **{fmt_pct(s_cf['eer'])}** | **{fmt_num(s_cf['auc'], 4)}** | {fmt_pct(s_cf.get('tar_at_far_1'))} | {d_eer_full:+.2f} p.p. ({d_eer_fvc:+.2f} p.p. vs `fvc`) |",
    ]
    if c_test_ex:
        st = c_test_ex["metrics"]
        d_test = 100 * (st["eer"]["mean"] - s_a["eer"]["mean"])
        lines.append(
            f"| **FVC2002 DB1 / `test`** *(cross-dataset, `exhaustive`, 20 dedos)* | 560 / 12.160 | {fmt_num(st['threshold'], 4)} | {fmt_pct(st['fmr'])} | {fmt_pct(st['fnmr'])} | {fmt_num(st['eer_threshold_own_set'], 4)} | **{fmt_pct(st['eer'])}** | **{fmt_num(st['auc'], 4)}** | {fmt_pct(st.get('tar_at_far_1'))} | {d_test:+.2f} p.p. |"
        )
    if c_test_fvc:
        stf = c_test_fvc["metrics"]
        d_tf = 100 * (stf["eer"]["mean"] - a04_fvc["metrics"]["eer"]["mean"])
        lines.append(
            f"| **FVC2002 DB1 / `test`** *(cross-dataset, `fvc`, 20 dedos)* | 560 / 190 | {fmt_num(stf['threshold'], 4)} | {fmt_pct(stf['fmr'])} | {fmt_pct(stf['fnmr'])} | {fmt_num(stf['eer_threshold_own_set'], 4)} | **{fmt_pct(stf['eer'])}** | **{fmt_num(stf['auc'], 4)}** | {fmt_pct(stf.get('tar_at_far_1'))} | {d_tf:+.2f} p.p. vs `fvc` |"
        )

    lines += [
        "",
        "## 3. Discussão Técnica: Queda de Desempenho ($\\Delta$EER) e Deslocamento de Threshold ($\\Delta\\tau$)",
        "",
        "1. **Pequena degradação intrínseca de separabilidade ($\\Delta\\text{EER} \\approx +0{,}9\\text{ a }+1{,}7\\text{ p.p.}$):**",
        "   - No protocolo exaustivo sobre o split de teste de 20 dedos, o EER passa de **15,02% ± 0,64%** (FVC2004) para **15,94% ± 0,60%** (FVC2002, $\\Delta\\text{EER} = +0{,}92\\text{ p.p.}$). No set A completo da FVC2002 (7.750 pares oficiais FVC), o EER é **16,68% ± 0,76%** ($+1{,}05\\text{ p.p.}$ em relação ao modo `fvc` da FVC2004, que é 15,63%).",
        "   - Essa manutenção de desempenho entre bases coletadas com sensores ópticos diferentes (CrossMatch V300 na FVC2004 vs. Identix TouchView II na FVC2002) deve-se a duas escolhas do pré-processamento (Spec 02): (a) o **recorte em janela fixa de 400×400 px** centrada na ROI, que preserva a escala física das cristas e vales porque ambas as bases têm 500 dpi; e (b) a **normalização z-score restrita à máscara da ROI**, que remove diferenças de brilho médio e contraste de fundo entre os dois sensores.",
        "   - Além disso, a FVC2004 DB1 foi coletada com distorções elásticas e variações de pressão deliberadamente severas; treinar nela força o backbone a aprender representações mais tolerantes que transferem bem para a FVC2002 DB1.",
        "2. **Deslocamento positivo dos scores e efeito no threshold congelado ($\\tau_{\\text{origem}} = 0{,}2105$ vs. $\\tau_{\\text{EER destino}} = 0{,}2474$):**",
        f"   - Na FVC2004 (`test`), as médias dos scores são $\\mu_{{\\text{{gen}}}} = {s_a['genuine_mean']['mean']:.4f}$ e $\\mu_{{\\text{{imp}}}} = {s_a['impostor_mean']['mean']:.4f}$. Na FVC2002 (`full`), ambas sobem para $\\mu_{{\\text{{gen}}}} = {s_cf['genuine_mean']['mean']:.4f}$ e $\\mu_{{\\text{{imp}}}} = {s_cf['impostor_mean']['mean']:.4f}$.",
        "   - **Causa geométrica (área de captura):** as imagens da FVC2004 têm 640×480 px (maiores que a janela de 400×400 px), enquanto as da FVC2002 têm **388×374 px** (ligeiramente menores que 400×400 px), recebendo uma estreita moldura de padding constante nas bordas ao serem centradas na janela de 400 px. Essa característica espacial compartilhada aumenta levemente a similaridade de cosseno basal entre quaisquer duas amostras da FVC2002.",
        f"   - **Consequência operacional:** como o limiar de decisão é congelado na validação da FVC2004 ($\\tau = {s_a['threshold']['mean']:.4f}$), aplicá-lo sem recalibração na FVC2002 opera abaixo do ponto de EER da base de destino ($\\tau_{{\\text{{EER destino}}}} = {s_cf['eer_threshold_own_set']['mean']:.4f}$), reduzindo a falsa rejeição (**FNMR = {fmt_pct(s_cf['fnmr'])}**), mas elevando a falsa aceitação (**FMR = {fmt_pct(s_cf['fmr'])}**). Isso ilustra na prática por que a calibração de threshold é sensível à mudança de sensor mesmo quando o extrator de embeddings generaliza bem em termos de EER/AUC.",
    ]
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
    cross_md = render_cross_matrix(all_summaries)
    if cross_md:
        (summary_dir / "cross_matrix.md").write_text(cross_md, encoding="utf-8", newline="\n")
    print(f"tabelas gravadas em {summary_dir.relative_to(resolve_path('.')).as_posix()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
