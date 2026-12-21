#!/usr/bin/env python3
"""Create the three concise comparison figures from final search_v2 tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "results/search_v2"
RUNTIME = ROOT / "runtime/search_v2"

# Okabe-Ito colorblind-safe categorical order (fixed per method/group).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#777777"]
SINGLE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]
MULTI_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5"]
SINGLE_LABEL = {
    "A": "A Original", "B": "B Cycle fix", "C": "C Geometry",
    "D": "D Binary", "E": "E Accum. rank", "F": "F Persistence", "G": "G Full"}
MULTI_LABEL = {
    "M0": "M0 Baseline", "M1": "M1 Geometry", "M2": "M2 Binary",
    "M3": "M3 Accum.+persist", "M4": "M4 Full", "M5": "M5 No semantic"}


def read_csv(path):
    if not path.exists():
        return []
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def style_ax(ax, title=None, xlabel=None, ylabel=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#dddddd", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#222222")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color="#333333")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color="#333333")
    ax.tick_params(labelsize=8, colors="#444444")


def boundary_compliance(path, group_col, groups, colors):
    rows = read_csv(path)
    if not rows:
        return None
    cols = list(rows[0].keys())
    print(path.name, "columns", len(cols), "rows", len(rows))
    return rows


def plot_discovery():
    episodes = read_csv(ART / "multi_episodes.csv")
    metrics = read_csv(ART / "multi_metrics.csv")
    main = [r for r in episodes if r.get("stage") == "multi_main"]
    if not main:
        return
    groups = [g for g in MULTI_ORDER if any(r.get("group") == g for r in main)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    steps = np.arange(0, 501)
    for i, g in enumerate(groups):
        rows = [r for r in main if r.get("group") == g]
        curves = []
        for r in rows:
            try:
                ds = json.loads(r.get("discovery_steps", "[]"))
            except Exception:
                ds = []
            curve = np.array([sum(1 for s in ds if s < t) for t in steps], float)
            curves.append(curve)
        if not curves:
            continue
        mean = np.mean(curves, axis=0)
        sem = np.std(curves, axis=0) / max(np.sqrt(len(curves)), 1)
        color = PALETTE[i % len(PALETTE)]
        ax.plot(steps, mean, color=color, linewidth=2.0, label=MULTI_LABEL.get(g, g))
        ax.fill_between(steps, mean - sem, mean + sem, color=color, alpha=0.12, linewidth=0)
    ax.axvspan(100, 100, color="#999999", linewidth=0.8, linestyle="--")
    for t in (100, 200, 300, 500):
        ax.axvline(t, color="#bbbbbb", linestyle=":", linewidth=0.8)
    style_ax(ax, "Instance discovery curve (HM3D chair, primary 12 tasks)", "Habitat actions", "Unique true reachable discoveries")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    # AUC bars
    bx = axes[1]
    vals, labels, colors = [], [], []
    by_group = {r["group"]: r for r in metrics if r.get("stage") == "multi_main"}
    for i, g in enumerate(groups):
        if g not in by_group:
            continue
        vals.append(fnum(by_group[g].get("discovery_auc")) or 0.0)
        labels.append(MULTI_LABEL.get(g, g))
        colors.append(PALETTE[i % len(PALETTE)])
    y = np.arange(len(vals))
    bx.barh(y, vals, color=colors, height=0.62)
    bx.set_yticks(y)
    bx.set_yticklabels(labels, fontsize=8)
    bx.invert_yaxis()
    for yi, v in zip(y, vals):
        bx.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=8, color="#333333")
    style_ax(bx, "Normalized Discovery AUC", "AUC (budget 500)", None)
    bx.set_xlim(0, max(vals + [0.1]) * 1.22)
    fig.tight_layout()
    fig.savefig(ART / "discovery.png", dpi=170)
    plt.close(fig)


def plot_repetition():
    sm = read_csv(ART / "metrics.csv")
    mm = read_csv(ART / "multi_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    # Single redundant search distance
    srows = {r["group"]: r for r in sm if r.get("stage") == "normal"}
    groups = [g for g in SINGLE_ORDER if g in srows]
    vals = [fnum(srows[g].get("redundant_search_distance_m")) or 0.0 for g in groups]
    ax = axes[0]
    ax.bar(np.arange(len(groups)), vals,
           color=[PALETTE[SINGLE_ORDER.index(g) % len(PALETTE)] for g in groups], width=0.65)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([SINGLE_LABEL.get(g, g) for g in groups], rotation=25, ha="right", fontsize=7)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    style_ax(ax, "Single-goal redundant search distance", None, "metres (conservative stall metric)")
    # Multi redundant search distance
    mrows = {r["group"]: r for r in mm if r.get("stage") == "multi_main"}
    mgroups = [g for g in MULTI_ORDER if g in mrows]
    mvals = [fnum(mrows[g].get("redundant_search_distance_m")) or 0.0 for g in mgroups]
    ax = axes[1]
    ax.bar(np.arange(len(mgroups)), mvals,
           color=[PALETTE[MULTI_ORDER.index(g) % len(PALETTE)] for g in mgroups], width=0.65)
    ax.set_xticks(np.arange(len(mgroups)))
    ax.set_xticklabels([MULTI_LABEL.get(g, g) for g in mgroups], rotation=25, ha="right", fontsize=7)
    for i, v in enumerate(mvals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    style_ax(ax, "Multi-instance redundant search distance", None, "metres (common public evaluator)")
    # Frontier hold/release counts (normal single)
    ax = axes[2]
    holds = [fnum(srows[g].get("frontier_holds")) or 0 for g in groups]
    releases = [fnum(srows[g].get("frontier_releases")) or 0 for g in groups]
    sw = [fnum(srows[g].get("frontier_switches")) or 0 for g in groups]
    x = np.arange(len(groups))
    w = 0.26
    ax.bar(x - w, holds, width=w, color="#0072B2", label="holds")
    ax.bar(x, sw, width=w, color="#E69F00", label="switches")
    ax.bar(x + w, releases, width=w, color="#D55E00", label="releases")
    ax.set_xticks(x)
    ax.set_xticklabels([SINGLE_LABEL.get(g, g) for g in groups], rotation=25, ha="right", fontsize=7)
    style_ax(ax, "Frontier decisions (single-goal normal)", None, "count")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(ART / "repetition.png", dpi=170)
    plt.close(fig)


def plot_evidence():
    eq = read_csv(ART / "evidence_quality.csv")
    qsum = {}
    if (RUNTIME / "analysis/evidence_quality_summary.json").exists():
        qsum = json.loads((RUNTIME / "analysis/evidence_quality_summary.json").read_text())
    if not eq:
        return
    groups = sorted(set(r["group"] for r in eq))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    terms = [("q", "Target-surface mean Q bin", "hit_rate"),
             ("distance_m", "Target distance bin (m)", "hit_rate"),
             ("angle_deg", "Optical-axis angle bin (deg)", "hit_rate"),
             ("e_before", "Previous search evidence E_before bin", "hit_rate")]
    colors = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}
    for ax, (term, title, valkey) in zip(axes.flat, terms):
        for g in groups:
            rows = [r for r in eq if r["group"] == g and r["term"] == term]
            rows.sort(key=lambda r: float(r["bin_low"]))
            xs, ys, ns = [], [], []
            for r in rows:
                n = int(float(r["frames"]))
                hr = fnum(r.get("hit_rate"))
                if n <= 0 or hr is None:
                    continue
                xs.append((float(r["bin_low"]) + float(r["bin_high"])) / 2.0)
                ys.append(hr)
                ns.append(n)
            if xs:
                ax.plot(xs, ys, marker="o", markersize=5, linewidth=2.0,
                        color=colors[g], label=g + (" (counterfactual surface model)" if g == "A" else ""))
                for x0, y0, n0 in zip(xs, ys, ns):
                    ax.annotate(f"n={n0}", (x0, y0), textcoords="offset points", xytext=(0, 5),
                                fontsize=6, color="#666666", ha="center")
        style_ax(ax, title, None, "verified true-detection frame rate")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Surface-aware observation quality vs GT-verified target detection (offline trajectory replay)",
                 fontsize=11, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(ART / "evidence.png", dpi=170)
    plt.close(fig)


def main():
    plot_discovery()
    plot_repetition()
    plot_evidence()
    print("plots written", [p.name for p in ART.glob("*.png")])


if __name__ == "__main__":
    main()
