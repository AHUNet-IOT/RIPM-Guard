#!/usr/bin/env python3
"""Draw RIPM-Guard Figures 3–5 from evaluation outputs. No inference or API calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TASKS = ("csqa", "mmlu", "gsm8k", "ta", "ma")
TOPOLOGIES = ("random", "chain", "tree", "star")
ATTACKS = ("overt", "covert")
METHODS = ("Inherent Defense", "AgentSafe", "AgentXposed-Kick", "G-Safeguard",
           "GUARDIAN", "INFA-Guard", "RIPM-Guard")
VARIANTS = ("w/o BE", "w/o TM", "w/o TP", "w/o SC", "Src-only", "Prune", "Ours")
COLORS = dict(zip(METHODS, ("#65717E", "#99541F", "#8983BA", "#EDAD3F",
                            "#CF5248", "#289980", "#164B80")))
ALIASES = {m.lower(): m for m in METHODS}
ALIASES.update({"no defense": METHODS[0], "no_defense": METHODS[0], "gsafe": METHODS[3],
                "infa": METHODS[5], "ours": METHODS[6], "ripm_guard": METHODS[6]})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=Path("results/aggregate"))
    p.add_argument("--detection-dir", type=Path, default=Path("results/detection"))
    p.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    p.add_argument("--figures", nargs="+", type=int, choices=(3, 4, 5), default=[3, 4, 5])
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--format", choices=("png", "pdf", "both"), default="both")
    return p.parse_args()


def load_csv(path):
    if not path.is_file():
        raise ValueError(f"Missing {path}. See tools/README.md for the expected inputs.")
    return pd.read_csv(path, encoding="utf-8-sig")


def validate(df, dimensions, scores, name):
    """Require one observation per condition before taking equal means."""
    missing = (set(dimensions) | set(scores)) - set(df.columns)
    if missing or df.empty:
        raise ValueError(f"{name}: no data or missing columns {sorted(missing)}")
    df = df.copy()
    for key in dimensions:
        if key == "round_index":
            df[key] = pd.to_numeric(df[key], errors="raise")
        elif key != "variant":
            df[key] = df[key].astype(str).str.strip().str.lower()
            if key == "method":
                df[key] = df[key].replace(ALIASES)
    for key in scores:
        df[key] = pd.to_numeric(df[key], errors="raise")
        if not df[key].between(0, 1).all():
            raise ValueError(f"{name}: {key} must contain fractions in [0, 1]")
    if "method" in dimensions:
        available = set(df["method"])
        extra = available - set(dimensions["method"])
        if extra:
            raise ValueError(f"{name}: unknown method labels {sorted(extra)}")
        dimensions["method"] = [m for m in dimensions["method"] if m in available]
        print(f"{name} methods: {', '.join(dimensions['method'])}")
    keys = list(dimensions)
    index = pd.MultiIndex.from_frame(df[keys])
    expected = pd.MultiIndex.from_product(list(dimensions.values()), names=keys)
    if index.has_duplicates:
        raise ValueError(f"{name}: duplicate condition {index[index.duplicated()][0]}")
    absent, extra = expected.difference(index), index.difference(expected)
    if len(absent) or len(extra):
        raise ValueError(f"{name}: missing {list(absent[:3])}, unexpected {list(extra[:3])}")
    return df[keys + scores]


def detection_data(args):
    """Fig. 3 uses node accuracy and positive-class F1 at t=3."""
    path = args.results_dir / "source_detection.csv"
    parts = []
    if path.is_file():
        table = load_csv(path)
        if "target" in table:
            table = table[table["target"].str.lower() == "source"]
        if "round_index" in table:
            table = table[pd.to_numeric(table["round_index"]) == 3]
        parts.append(table.rename(columns={"setting": "attack_type", "accuracy": "source_accuracy",
                                           "f1": "source_f1"}))
    rows = []
    replay_modes = set()
    for file in sorted(args.detection_dir.rglob("four_topology_mean.json")):
        run = json.loads(file.read_text(encoding="utf-8-sig"))
        replay_modes.add(run.get("prefix_replay", False))
        for topology, metrics in run["per_topology"].items():
            rows.append(dict(method="RIPM-Guard", task=run["task"], attack_type=run["attack_type"],
                             topology=topology, source_accuracy=metrics["source_accuracy"],
                             source_f1=metrics["source_f1"]))
    if len(replay_modes) > 1:
        raise ValueError("Fig. 3: keep single-pass and prefix replay outputs in separate directories")
    if rows:
        parts.append(pd.DataFrame(rows))
    if not parts:
        raise ValueError(f"Fig. 3 needs {path} or four_topology_mean.json under {args.detection_dir}")
    scores = ["source_accuracy", "source_f1"]
    df = validate(pd.concat(parts, ignore_index=True),
                  dict(method=METHODS[2:], attack_type=ATTACKS, task=TASKS, topology=TOPOLOGIES),
                  scores, "Fig. 3")
    return df.groupby(["method", "attack_type", "task"], as_index=False)[scores].mean()


def defense_data(args):
    """Fig. 4 averages four topologies per task, then five tasks per round."""
    scores = ["ASR", "MDSR"]
    df = validate(load_csv(args.results_dir / "round_dynamics.csv"),
                  dict(method=METHODS, attack_type=ATTACKS, task=TASKS,
                       topology=TOPOLOGIES, round_index=range(4)), scores, "Fig. 4")
    keys = ["method", "attack_type", "round_index"]
    tasks = df.groupby(keys + ["task"], as_index=False)[scores].mean()
    return tasks.groupby(keys, as_index=False)[scores].mean()


def ablation_data(args):
    """Fig. 5 compares isolated model variants and defense controls."""
    scores = ["ASR@3", "MDSR@3"]
    df = validate(load_csv(args.results_dir / "ablation_results.csv"),
                  dict(variant=VARIANTS, task=("ta", "ma", "gsm8k"), attack_type=["covert"],
                       topology=["random"]), scores, "Fig. 5")
    return df.groupby("variant")[scores].mean().loc[list(VARIANTS)].reset_index()


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.5, color="#DCE3E9")
    ax.tick_params(length=2.5, pad=3)


def comparison_plot(data, number):
    bars = number == 3
    methods = [m for m in METHODS if m in set(data["method"])]
    scores = ("source_accuracy", "source_f1") if bars else ("ASR", "MDSR")
    labels = ("Acc (%)", "F1 (%)") if bars else ("ASR (%)", "MDSR (%)")
    x = np.arange(5 if bars else 4)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.55 if bars else 4.15), sharex=True, sharey="row")
    legend_rows = 2 if len(methods) > 5 else 1
    fig.subplots_adjust(top=.83 if legend_rows == 1 else .79, bottom=.085 if bars else .11,
                        left=.077, right=.985, wspace=.1, hspace=.15)
    for j, attack in enumerate(ATTACKS):
        axes[0, j].set_title(attack.capitalize() + " attacks", pad=5)
        part = data[data.attack_type == attack]
        for i, score in enumerate(scores):
            ax = axes[i, j]
            style_axis(ax)
            if j == 0:
                ax.set_ylabel(labels[i])
            for k, method in enumerate(methods):
                one = part[part.method == method]
                if bars:
                    y = one.set_index("task").loc[list(TASKS), score].to_numpy() * 100
                    width = min(.8 / len(methods), .46)
                    offset = (k - (len(methods)-1)/2) * width
                    ax.bar(x + offset, y, width=.93*width, color=COLORS[method], label=method)
                else:
                    y = one.sort_values("round_index")[score].to_numpy() * 100
                    idx = METHODS.index(method)
                    ax.plot(x, y, color=COLORS[method], marker="os^vDPX"[idx],
                            markersize=4, linestyle="--" if idx < 2 else "-",
                            lw=1.8 if method == "RIPM-Guard" else 1.15, label=method)
            if bars:
                ax.set(xticks=x, xticklabels=[t.upper() for t in TASKS],
                       xlim=(-.5, 4.5), ylim=(0, 102), yticks=range(0, 101, 25))
            else:
                lower = 0 if i == 0 else min(40, max(0, 10*np.floor(10*data[score].min())-10))
                upper = max(50, 10*np.ceil(10*data[score].max())) if i == 0 else 100
                ax.set(xticks=x, xlim=(-.09, 3.09), ylim=(lower-1, upper+1))
                if i == 1:
                    ax.set_xlabel("Round")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, ncols=4 if legend_rows == 2 else len(methods),
               handlelength=1.7, handletextpad=.45, columnspacing=1.15)
    return fig


def ablation_plot(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.2))
    fig.subplots_adjust(left=.067, right=.99, top=.96, bottom=.24, wspace=.24)
    for ax, key in zip(axes, ("ASR@3", "MDSR@3")):
        style_axis(ax)
        y = data[key].to_numpy() * 100
        bars = ax.bar(range(7), y, width=.72, color=["#80A5C5"]*4 + ["#E5A453"]*2 + ["#164B80"])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)
        ax.set(xticks=range(7), xticklabels=list(VARIANTS), xlim=(-.55, 6.55),
               ylim=(0, max(20 if key == "ASR@3" else 100, 1.18*max(y))), ylabel=key+" (%)")
        ax.tick_params(axis="x", rotation=32, labelsize=7.3)
    return fig


def main():
    args = parse_args()
    loaders = {3: detection_data, 4: defense_data, 5: ablation_data}
    names = {3: "fig3_source_detection", 4: "fig4_round_dynamics", 5: "fig5_ablation"}
    try:
        frames = {n: loaders[n](args) for n in args.figures}
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Cannot prepare figure inputs: {exc}") from exc
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": .7,
                         "axes.titlesize": 9, "axes.titleweight": "bold", "legend.fontsize": 7.7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    data_dir = args.out_dir / "figure_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    formats = ("pdf", "png") if args.format == "both" else (args.format,)
    for n, data in frames.items():
        data.to_csv(data_dir / (names[n] + ".csv"), index=False)
        fig = ablation_plot(data) if n == 5 else comparison_plot(data, n)
        for ext in formats:
            path = args.out_dir / ext / f"{names[n]}.{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=args.dpi, bbox_inches="tight", pad_inches=.055)
            print(f"wrote={path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
