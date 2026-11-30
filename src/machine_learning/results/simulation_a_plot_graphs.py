"""Recreate four figures from the saved console tables in simulation_a.md.

Run from any directory (no model training or raw market data is needed):
    python simulation_a_plot_graphs.py
    python simulation_a_plot_graphs.py --results /path/to/simulation_a.md --output-dir figures
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASETS = {
    "REAL data, all features": "real_all",
    "REAL data, return features only": "real_returns",
    "SYNTHETIC: pure noise (no signal)": "noise",
    "SYNTHETIC: noise + simulated trend": "wave",
}
MODELS = ["logistic", "random_forest", "xgboost"]
LABELS = ["Logistic", "Random forest", "XGBoost"]
COLORS = ["#245A81", "#D59B35", "#4A8E7C"]


def parse_results(path: Path) -> dict:
    """Read printed tables, rejecting duplicate or incomplete measurements."""
    results = {}
    dataset = task = horizon = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line in DATASETS:
            dataset, task = DATASETS[line], None
            continue
        match = re.match(r"(Trend|Volatility) \(.*?next (\d+) days", line)
        if match and dataset:
            task, horizon = match[1].lower(), int(match[2])
            key = (horizon, dataset, task)
            if key in results:
                raise ValueError(f"Duplicate table {key}; select one run per horizon.")
            results[key] = {}
            continue
        if line.startswith(("Regimes (", "Process finished", "Dataset:")):
            task = None
        if task is None:
            continue
        row = re.match(r"(.+?)\s+(-?\d+\.\d+(?:[eE][+-]?\d+)?)\s+"
                       r"(-?\d+\.\d+(?:[eE][+-]?\d+)?)(?:\s+"
                       r"(-?\d+\.\d+(?:[eE][+-]?\d+)?))?$", line)
        if not row:
            continue
        name = row[1].strip()
        model = "baseline" if name.startswith("baseline (") else name
        expected = {"baseline", *(MODELS if task == "trend" else
                                      ["ridge", "random_forest", "xgboost"])}
        if model not in expected:
            continue
        numbers = [float(x) for x in row.groups()[1:] if x is not None]
        metrics = ["accuracy", "f1", "auc"] if task == "trend" else ["mae", "rmse"]
        if len(numbers) != len(metrics) or not np.isfinite(numbers).all():
            raise ValueError(f"Malformed metric row: {line}")
        if model in results[(horizon, dataset, task)]:
            raise ValueError(f"Duplicate model row: {line}")
        results[(horizon, dataset, task)][model] = dict(zip(metrics, numbers))
    horizons = sorted({key[0] for key in results})
    if not horizons:
        raise ValueError(f"No logged metric tables were found in {path}")
    for h in horizons:
        for ds in DATASETS.values():
            for task_name in ["trend", "volatility"]:
                models = {"baseline", *(MODELS if task_name == "trend" else
                                         ["ridge", "random_forest", "xgboost"])}
                table = results.get((h, ds, task_name), {})
                if set(table) != models:
                    raise ValueError(f"Incomplete {h}-day {ds} {task_name} table")
                for values in table.values():
                    if task_name == "trend" and not all(0 <= x <= 1 for x in values.values()):
                        raise ValueError("Classification metrics must lie between 0 and 1")
                    if task_name == "volatility" and min(values.values()) < 0:
                        raise ValueError("Regression errors must be nonnegative")
    return results


def metric(data, horizon, dataset, task, model, name):
    return data[(horizon, dataset, task)][model][name]


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E9EC", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)


def save(fig, output, name):
    fig.savefig(output / name, dpi=300, facecolor="white")
    plt.close(fig)


def create_figures(data, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    horizons = sorted({key[0] for key in data})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 8, "axes.titleweight": "bold"})

    # Figure 1: identical six-feature specification across real and control data.
    fig, axes = plt.subplots(1, len(horizons), figsize=(7.2, 2.05), squeeze=False)
    x, width = np.arange(3), 0.24
    for ax, h in zip(axes.flat, horizons):
        for i, (ds, label) in enumerate([("real_returns", "Real"),
                                         ("noise", "Noise"), ("wave", "Noise + trend")]):
            values = [metric(data, h, ds, "trend", m, "auc") for m in MODELS]
            ax.bar(x + (i - 1) * width, values, width, color=COLORS[i], label=label)
        ax.axhline(0.5, color="#444444", ls="--", lw=0.8)
        ax.set(title=f"{h} days", ylim=(0, 0.8), xticks=x, xticklabels=LABELS)
        ax.tick_params(axis="x", labelsize=7)
        style_axis(ax)
    axes.flat[0].set_ylabel("Direction AUC")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.35, w_pad=1)
    save(fig, output, "01_direction_controls.png")

    # Figure 2: paired feature ablation; shared zoomed axis makes small changes visible.
    fig, axes = plt.subplots(1, len(horizons), figsize=(7.2, 1.8), squeeze=False)
    all_aucs = [metric(data,h,ds,"trend",m,"auc") for h in horizons
                for ds in ["real_returns", "real_all"] for m in MODELS]
    lo, hi = min(0.5, min(all_aucs)) - 0.005, max(all_aucs) + 0.01
    for ax, h in zip(axes.flat, horizons):
        for j, m in enumerate(MODELS):
            a = metric(data, h, "real_returns", "trend", m, "auc")
            b = metric(data, h, "real_all", "trend", m, "auc")
            ax.plot([a, b], [j, j], color="#ADB7BD", lw=2)
            ax.scatter(a, j, color=COLORS[0], s=28, label="Six features" if j == 0 else None, zorder=3)
            ax.scatter(b, j, color=COLORS[1], marker="D", s=24,
                       label="Nine features" if j == 0 else None, zorder=3)
        ax.set(title=f"{h} days", xlim=(lo, hi), yticks=np.arange(3), yticklabels=LABELS,
               xlabel="AUC  (zoomed scale)", ylim=(2.5, -0.5))
        style_axis(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.53, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.87), pad=0.35, w_pad=1.3)
    save(fig, output, "02_feature_comparison.png")

    # Figure 3: raw volatility errors, with the nine-feature real-data models.
    fig, ax = plt.subplots(figsize=(7.2, 1.95))
    models = ["baseline", "ridge", "random_forest", "xgboost"]
    x, width = np.arange(len(models)), 0.75 / len(horizons)
    for i, h in enumerate(horizons):
        vals = [metric(data, h, "real_all", "volatility", m, "mae") for m in models]
        bars = ax.bar(x + (i - (len(horizons) - 1) / 2) * width, vals, width,
                      label=f"{h} days", color=COLORS[i % len(COLORS)])
        ax.bar_label(bars, labels=[f"{v:.4f}" for v in vals], fontsize=7, padding=2)
    ymax = max(metric(data,h,"real_all","volatility",m,"mae") for h in horizons for m in models)
    ax.set(xticks=x, xticklabels=["Last 7-day volatility", "Ridge", "Random forest", "XGBoost"],
           ylabel="Volatility MAE", ylim=(0, ymax * 1.35))
    ax.legend(ncol=len(horizons), frameon=False, loc="upper right")
    style_axis(ax)
    fig.tight_layout(pad=0.45)
    save(fig, output, "03_volatility_errors.png")

    # Figure 4: relative MAE reduction; use six features for every data condition.
    fig, ax = plt.subplots(figsize=(7.2, 1.95))
    x, width = np.arange(len(horizons)), 0.24
    improvements = []
    for i, (ds, label) in enumerate([("real_returns", "Real"), ("noise", "Noise"),
                                     ("wave", "Noise + trend")]):
        vals = []
        for h in horizons:
            base = metric(data, h, ds, "volatility", "baseline", "mae")
            if base == 0:
                raise ValueError("Cannot divide by a zero baseline MAE")
            error = metric(data, h, ds, "volatility", "xgboost", "mae")
            vals.append(100 * (base - error) / base)
        improvements.extend(vals)
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=COLORS[i])
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=[f"{h}-day horizon" for h in horizons],
           ylabel="MAE reduction (%)", ylim=(min(0,min(improvements)*1.2),max(improvements)*1.42))
    ax.legend(ncol=3, frameon=False, loc="upper left")
    style_axis(ax)
    fig.tight_layout(pad=0.45)
    save(fig, output, "04_volatility_controls.png")
    return horizons


def main():
    res = '/Users/orenhadri/Documents/לימודים תואר שני/project_finance_analysis/finance_markets_analysis/src/machine_learning/results/simulation_a.md'
    data = parse_results(Path(res))
    output_dir = Path("/Users/orenhadri/Documents/לימודים תואר שני/project_finance_analysis/finance_markets_analysis/src/machine_learning/results/figures")
    horizons = create_figures(data, output_dir)
    print(f"Created four figures for horizons {horizons} in {output_dir}")


if __name__ == "__main__":
    main()
