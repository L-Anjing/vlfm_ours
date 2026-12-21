"""Static summary figures for the frozen N3 evaluation (offline plots only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/nav_backend_n3"
BASE = ROOT / "runtime/nav_n3"
METHODS = ["N0", "N1", "N2", "N2L", "N3_A", "N3_full", "N3_C", "N3_raw"]
LABELS = {
    "N0": "N0 PointNav", "N1": "N1 A* Lookahead", "N2": "N2 SCAN RGB-D",
    "N2L": "N2-L SCAN LiDAR", "N3_A": "N3-A Discrete + legacy goal",
    "N3_full": "N3-B Discrete + Explore resolver", "N3_C": "N3-C Discrete + dual resolver",
    "N3_raw": "N3-Raw direct discrete",
}
# Default categorical palette (validated light-mode, fixed order).
COLORS = dict(zip(METHODS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                            "#e87ba4", "#008300", "#4a3aa7", "#e34948"]))
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#dedcd5"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x", color=GRID, lw=.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def bar_panel(ax, values, title, xlabel, micro=None, note=None):
    y = np.arange(len(METHODS))
    vals = np.array([values.get(m, np.nan) for m in METHODS], float)
    colors = [COLORS[m] for m in METHODS]
    ax.barh(y, np.nan_to_num(vals), height=.68, color=colors, zorder=2)
    if micro is not None:
        mic = np.array([micro.get(m, np.nan) for m in METHODS], float)
        ax.scatter(mic, y, s=22, color=INK, marker="D", zorder=4,
                   label="segment micro mean")
    for i, v in enumerate(vals):
        if np.isfinite(v):
            ax.text(min(1.02, v + .015), i, f"{v:.2f}", va="center", fontsize=8.5,
                    color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[m] for m in METHODS], color=MUTED, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(.05, min(1.12, np.nanmax(vals) * 1.25)))
    ax.set_title(title, fontsize=11, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=9)
    if note:
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=7.5, color=MUTED,
                ha="left")
    style(ax)


def reach_plot():
    ep = pd.read_csv(DEST / "episodes.csv")
    ra = pd.read_csv(DEST / "frontier_reach_audit.csv")
    epm = ep.groupby("backend").mean(numeric_only=True)
    legacy = epm.loc[METHODS, "legacy_frontier_reach"].to_dict()
    macro = {}
    micro = {}
    for k in ["physical", "approach", "productive", "completion", "nav_failure"]:
        q = ra[(ra.scope == "all") & (ra.measure == k)].set_index("method")
        macro[k] = q.reindex(METHODS)["macro"].to_dict()
        micro[k] = q.reindex(METHODS)["micro"].to_dict()
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), facecolor=SURFACE)
    titles = [
        ("legacy_frontier_reach", "Legacy Frontier Reach", "per-episode mean"),
        ("physical", "Physical Reach (<= 0.25 m)", "macro bars / segment micro dots"),
        ("approach", "Approach Reach (<= 0.25 m)", "macro bars / segment micro dots"),
        ("productive", "Productive Completion", "new geometry in frozen support"),
        ("completion", "Effective Frontier Completion", "physical | approach | productive"),
        ("nav_failure", "Navigation Failure", "planner / controller failure"),
    ]
    for ax, (key, title, note) in zip(axes.flat, titles):
        if key == "legacy_frontier_reach":
            bar_panel(ax, legacy, title, "rate (12 episodes)", note=note)
        else:
            bar_panel(ax, macro[key], title, "rate (12 episodes)",
                      micro=micro[key], note=note)
    fig.suptitle("Frontier Reach Audit — 12 frozen HM3D ObjectNav episodes",
                 fontsize=15, color=INK, x=.035, ha="left", y=.985)
    fig.text(.035, .015,
             "Bars = per-episode macro mean (all segments); diamonds = segment-pooled micro mean. "
             "Reach thresholds follow frozen config (0.25 m physical/approach, 0.9 m legacy stop). "
             "N3-Raw has no segments in some episodes and reflects early failures.",
             fontsize=8.2, color=MUTED)
    fig.tight_layout(rect=(0, .035, 1, .95), w_pad=2.6, h_pad=2.1)
    fig.savefig(DEST / "reach.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def efficiency_plot():
    ep = pd.read_csv(DEST / "episodes.csv")
    m = ep.groupby("backend").mean(numeric_only=True).loc[METHODS]
    specs = [
        ("steps", "Mean steps", "actions"),
        ("path_length_m", "Mean travel distance", "metres"),
        ("turns", "Mean turn actions", "actions"),
        ("collision_count", "Mean collisions", "count"),
        ("nav_replans", "Mean navigation replans", "count"),
        ("recovery_steps", "Mean recovery steps", "steps"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), facecolor=SURFACE)
    for ax, (key, title, unit) in zip(axes.flat, specs):
        vals = m[key].to_dict()
        y = np.arange(len(METHODS))
        colors = [COLORS[x] for x in METHODS]
        ax.barh(y, [vals[x] for x in METHODS], height=.68, color=colors, zorder=2)
        for i, x in enumerate(METHODS):
            v = vals[x]
            ax.text(v + max(max(vals.values()), 1) * .015, i, f"{v:.1f}" if v >= 100 else f"{v:.2f}",
                    va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[x] for x in METHODS], fontsize=8.5, color=MUTED)
        ax.invert_yaxis()
        ax.set_xlim(0, max(max(vals.values()), 1) * 1.20)
        ax.set_title(title, fontsize=11, loc="left", pad=8)
        ax.set_xlabel(unit, fontsize=9)
        style(ax)
    fig.suptitle("Navigation Efficiency — all 12 frozen episodes (mean per episode)",
                 fontsize=15, color=INK, x=.035, ha="left", y=.985)
    fig.text(.035, .015,
             "N3-Raw stops early on 11/12 tasks; its short paths/steps are failure artifacts, not efficiency. "
             "Success/failure split is in navigation_efficiency.csv.",
             fontsize=8.2, color=MUTED)
    fig.tight_layout(rect=(0, .035, 1, .95), w_pad=2.6, h_pad=2.1)
    fig.savefig(DEST / "efficiency.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def trajectory_plot():
    manifest = json.loads((DEST / "manifest_n3.json").read_text())
    task_target = {int(t["task"]): t["target"] for t in manifest["tasks"]}
    show = [4, 7, 8, 12, 18, 20]
    linestyles = {"N0": "-", "N1": "--", "N2": "-.", "N2L": ":",
                  "N3_A": "-", "N3_full": "-", "N3_C": "--", "N3_raw": ":"}
    widths = {"N0": 1.7, "N1": 1.5, "N2": 1.5, "N2L": 1.5,
              "N3_A": 1.8, "N3_full": 2.2, "N3_C": 1.5, "N3_raw": 1.2}
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), facecolor=SURFACE)
    for ax, task in zip(axes.flat, show):
        for g in METHODS:
            run_root = ROOT / "runtime/nav_backend/runs" if g in ("N0", "N1", "N2", "N2L") else BASE / "runs"
            p = run_root / g / f"task_{task:02d}" / "episode.json"
            ep = json.loads(p.read_text())
            xy = np.asarray(ep["trajectory"], float)[:, :2]
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS[g], ls=linestyles[g],
                    lw=widths[g], alpha=.92, zorder=3 if g in ("N3_full", "N3_A") else 2)
            ax.scatter(xy[-1, 0], xy[-1, 1], s=14, color=COLORS[g], zorder=4,
                       edgecolors=SURFACE, linewidths=.5)
        # start marker from N0 (identical start for all)
        ep0 = json.loads((ROOT / "runtime/nav_backend/runs/N0" / f"task_{task:02d}" / "episode.json").read_text())
        xy0 = np.asarray(ep0["trajectory"], float)[:, :2]
        ax.scatter(xy0[0, 0], xy0[0, 1], marker="^", s=70, color=INK,
                   edgecolors=SURFACE, zorder=6)
        ax.set_title(f"Task {task:02d} · target: {task_target[task]}",
                     fontsize=11, loc="left", pad=8, color=INK)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("bottom", "left"):
            ax.spines[s].set_color(GRID)
        ax.set_xlabel("world x (m)", fontsize=8.5, color=MUTED)
        ax.set_ylabel("world y (m)", fontsize=8.5, color=MUTED)
    handles = [plt.Line2D([0], [0], color=COLORS[g], lw=2.4 if g == "N3_full" else 1.7,
                          ls=linestyles[g], label=LABELS[g]) for g in METHODS]
    handles.append(plt.Line2D([0], [0], marker="^", color="none", markerfacecolor=INK,
                              markersize=8, label="start (same for all methods)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8.8, bbox_to_anchor=(.5, .005), labelcolor=MUTED)
    fig.suptitle("Executed Trajectories — selected frozen tasks (all methods, same start/scale)",
                 fontsize=15, color=INK, x=.035, ha="left", y=.985)
    fig.text(.035, .93,
             "Plot is offline only; online decisions used no GT/NavMesh. Dots mark terminal poses.",
             fontsize=8.4, color=MUTED)
    fig.tight_layout(rect=(0, .075, 1, .915), w_pad=1.8, h_pad=1.8)
    fig.savefig(DEST / "trajectory.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    reach_plot()
    efficiency_plot()
    trajectory_plot()
    print("WROTE", DEST / "reach.png", DEST / "efficiency.png", DEST / "trajectory.png")
