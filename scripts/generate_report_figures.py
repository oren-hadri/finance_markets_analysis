"""Render the project figures from saved experiment outputs.

Run from the repository root:
    python scripts/generate_report_figures.py

The default output is data/report_figures/{ml,networks} in the repository.
Pass --export-cytoscape to export the saved before/after windows as GraphML.
Pass --render-cytoscape to also render those windows in Cytoscape Desktop.
This entry point reads the saved results. It does not train models, fit PCA,
estimate correlations, or recompute network metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.machine_learning.results.simulation_a_plot_graphs import metric, parse_results

PHASE_A = PROJECT / "src/machine_learning/results/simulation_a.md"
PHASE_B = PHASE_A.parent / "simulation_B_2"
NETWORKS = PROJECT / "data/graph"
DEFAULT_OUTPUT = PROJECT / "data/report_figures"
DEFAULT_CYTOSCAPE_OUTPUT = PROJECT.parent / "complex_networks/final/cytoscape"
CYTOSCAPE_WINDOWS = (("before", "2025-03-17"), ("after", "2025-04-16"))

INK = "#172a3b"
BLUE = "#245a81"
ORANGE = "#b35b2a"
TEAL = "#20796d"
GRAY = "#9aa8b2"
DIRECTION_MODELS = (
    ("logistic", "Logistic"),
    ("random_forest", "Random forest"),
    ("xgboost", "XGBoost"),
)
CONTROLS = (
    ("real_returns", "Real data", BLUE),
    ("noise", "Pure noise", ORANGE),
    ("wave", "Noise + signal", TEAL),
)


def save_figure(fig, output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / name, dpi=240, facecolor="white")
    plt.close(fig)


def style_axis(axis, grid_axis="y") -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=grid_axis, color="#dce3e8", linewidth=0.7)
    axis.set_axisbelow(True)


def horizons_in(results: dict) -> list[int]:
    return sorted({horizon for horizon, _, _ in results})


def plot_direction_controls(results: dict, output: Path) -> None:
    """Plot held-out AUC in simulation_a.md using six features for each input."""
    horizons = horizons_in(results)
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(10, 3.9), sharey=True, squeeze=False, layout="constrained"
    )
    x = np.arange(len(DIRECTION_MODELS))
    width = 0.24
    for axis, horizon in zip(axes.flat, horizons):
        for index, (dataset, label, color) in enumerate(CONTROLS):
            values = [metric(results, horizon, dataset, "trend", model, "auc")
                      for model, _ in DIRECTION_MODELS]
            axis.bar(x + (index - 1) * width, values, width, color=color, label=label)
        axis.axhline(0.5, color=INK, linewidth=1, linestyle="--")
        axis.set(
            title=f"{horizon} days", ylim=(0, 0.8), xticks=x,
            xticklabels=[label for _, label in DIRECTION_MODELS],
        )
        style_axis(axis)
    axes.flat[0].set_ylabel("Direction ROC AUC")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save_figure(fig, output, "01_direction_controls.png")


def plot_feature_comparison(results: dict, output: Path) -> None:
    """Plot real-data AUC in simulation_a.md for six versus nine features."""
    horizons = horizons_in(results)
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(10, 3.7), sharey=True, squeeze=False, layout="constrained"
    )
    for axis, horizon in zip(axes.flat, horizons):
        for row, (model, _) in enumerate(DIRECTION_MODELS):
            six = metric(results, horizon, "real_returns", "trend", model, "auc")
            nine = metric(results, horizon, "real_all", "trend", model, "auc")
            axis.plot([six, nine], [row, row], color=GRAY, linewidth=2)
            axis.scatter(six, row, s=42, label="Six features" if row == 0 else None,
                         color=BLUE, zorder=3)
            axis.scatter(nine, row, s=38, label="Nine features" if row == 0 else None,
                         color=ORANGE, marker="D", zorder=3)
        axis.axvline(0.5, color=INK, linewidth=1, linestyle="--")
        axis.set(
            title=f"{horizon} days", xlabel="ROC AUC", xlim=(0.49, 0.58),
            yticks=np.arange(len(DIRECTION_MODELS)),
            yticklabels=[label for _, label in DIRECTION_MODELS], ylim=(2.5, -0.5),
        )
        style_axis(axis, grid_axis="x")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    save_figure(fig, output, "02_feature_comparison.png")


def plot_volatility_errors(results: dict, output: Path) -> None:
    """Plot held-out MAE in simulation_a.md for the real data with nine features."""
    horizons = horizons_in(results)
    models = (
        ("baseline", "Past 7-day volatility"),
        ("ridge", "Ridge"),
        ("random_forest", "Random forest"),
        ("xgboost", "XGBoost"),
    )
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    x = np.arange(len(models))
    width = 0.75 / len(horizons)
    for index, horizon in enumerate(horizons):
        values = [metric(results, horizon, "real_all", "volatility", model, "mae")
                  for model, _ in models]
        offset = (index - (len(horizons) - 1) / 2) * width
        bars = axis.bar(x + offset, values, width, color=(BLUE, ORANGE, TEAL)[index % 3],
                        label=f"{horizon} days")
        axis.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
    axis.set(xticks=x, xticklabels=[label for _, label in models], ylabel="Volatility MAE")
    axis.margins(y=0.15)
    fig.legend(loc="outside upper center", ncols=len(horizons), frameon=False)
    style_axis(axis)
    save_figure(fig, output, "03_volatility_errors.png")


def plot_volatility_controls(results: dict, output: Path) -> None:
    """Plot XGBoost MAE reduction from simulation_a.md using six features.

    The percentage formula is the same as in simulation_a_plot_graphs.py:
    100 * (baseline MAE - model MAE) / baseline MAE, within each data condition.
    """
    horizons = horizons_in(results)
    fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    x, width = np.arange(len(horizons)), 0.24
    for index, (dataset, label, color) in enumerate(CONTROLS):
        values = []
        for horizon in horizons:
            baseline = metric(results, horizon, dataset, "volatility", "baseline", "mae")
            model = metric(results, horizon, dataset, "volatility", "xgboost", "mae")
            if baseline == 0:
                raise ValueError("Relative MAE reduction requires a nonzero baseline MAE")
            values.append(100 * (baseline - model) / baseline)
        bars = axis.bar(x + (index - 1) * width, values, width, label=label, color=color)
        axis.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=3)
    axis.set(
        xticks=x, xticklabels=[f"{horizon} days" for horizon in horizons],
        ylabel="XGBoost MAE reduction",
    )
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.margins(y=0.15)
    fig.legend(loc="outside upper center", ncols=3, frameon=False)
    style_axis(axis)
    save_figure(fig, output, "04_volatility_controls.png")


def read_phase_b() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the saved PCA and return correlation labels against the saved coin list."""
    scope = (PHASE_B / "analysis_scope.txt").read_text(encoding="utf-8").splitlines()
    coin_line = next((line for line in scope if line.startswith("Coins: ")), "")
    coins = coin_line.removeprefix("Coins: ").split(", ")
    if len(coins) != 13 or {"USDT", "USDC", "POL28321"}.intersection(coins):
        raise ValueError("Unexpected saved Phase B asset list")
    variance = pd.read_csv(PHASE_B / "pca_explained_variance.csv")
    weights = pd.read_csv(PHASE_B / "pca_weights.csv", index_col=0)
    correlation = pd.read_csv(PHASE_B / "daily_returns_pearson_correlation.csv", index_col=0)
    # The final scope sentence about stablecoins is static in the original script.
    # The dynamic coin list and the labels on both saved outputs identify the sample.
    if (coins != weights.index.tolist() or coins != correlation.index.tolist()
            or coins != correlation.columns.tolist()
            or weights.columns.tolist() != variance["component"].tolist()):
        raise ValueError("Saved Phase B results disagree on the asset or component labels")
    return variance, correlation


def plot_pca_explained_variance(variance: pd.DataFrame, output: Path) -> None:
    """Plot component shares read from Phase B pca_explained_variance.csv."""
    fig, axis = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ratios = variance["explained_variance_ratio"]
    bars = axis.bar(variance["component"], ratios, color=[BLUE] + [GRAY] * (len(ratios) - 1))
    axis.bar_label(bars, labels=[f"{ratios.iloc[0]:.1%}"] + [""] * (len(ratios) - 1), padding=5)
    axis.set(ylabel="Share of return variance", ylim=(0, 0.8))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    style_axis(axis)
    save_figure(fig, output, "05_pca_explained_variance.png")


def plot_returns_pearson_heatmap(correlation: pd.DataFrame, output: Path) -> None:
    """Render the saved Phase B daily_returns_pearson_correlation.csv matrix."""
    fig, axis = plt.subplots(figsize=(7.6, 6.4), layout="constrained")
    image = axis.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set(
        xticks=np.arange(len(correlation.columns)), xticklabels=correlation.columns,
        yticks=np.arange(len(correlation.index)), yticklabels=correlation.index,
    )
    axis.tick_params(axis="x", labelrotation=45)
    fig.colorbar(image, ax=axis, label="Pearson correlation", shrink=0.85)
    save_figure(fig, output, "06_daily_returns_pearson_heatmap.png")


def network_metric_panels(metrics, figsize):
    """Draw saved columns from each group's global_network_metrics.csv."""
    fig, axes_grid = plt.subplots(
        len(metrics), 1, figsize=figsize, sharex=True, squeeze=False, layout="constrained"
    )
    axes = axes_grid[:, 0]
    for folder, label, color in (
        ("crypto_only", "Crypto", BLUE),
        ("non_crypto", "Non-crypto", ORANGE),
    ):
        frame = pd.read_csv(NETWORKS / folder / "global_network_metrics.csv",
                            parse_dates=["Date"]).sort_values("Date")
        for axis, (column, ylabel) in zip(axes, metrics):
            axis.plot(frame["Date"], frame[column], color=color, marker="o",
                      markersize=2.6, linewidth=1.5, label=label)
            axis.set_ylabel(ylabel)
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel("Window end")
    for axis in axes:
        style_axis(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    return fig, axes


def plot_network_metrics(output: Path) -> None:
    """Plot Density, Modularity and Num_Communities from the two global metric CSVs.

    Inputs: data/graph/{crypto_only,non_crypto}/global_network_metrics.csv.
    """
    metrics = (
        ("Density", "Density"),
        ("Modularity", "Modularity"),
        ("Num_Communities", "Communities"),
    )
    fig, axes = network_metric_panels(metrics, (10, 5.6))
    axes[0].set_ylim(0, 1)
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    save_figure(fig, output, "01_group_metrics_over_time.png")


def plot_network_local_structure(output: Path) -> None:
    """Plot saved weighted clustering and mean distance on the largest component.

    Inputs: data/graph/{crypto_only,non_crypto}/global_network_metrics.csv.
    The plotted columns are Clustering_Coefficient and Avg_Path_Length.
    """
    metrics = (
        ("Clustering_Coefficient", "Weighted clustering"),
        ("Avg_Path_Length", "Mean path length"),
    )
    fig, axes = network_metric_panels(metrics, (10, 4.5))
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(bottom=0)
    save_figure(fig, output, "02_local_structure_over_time.png")


def plot_crypto_window_example(output: Path) -> None:
    """Draw the saved crypto_only nodes and edges for the window ending 2022-10-29.

    Inputs: data/graph/crypto_only/{nodes,edges}_window_2022-10-29.csv.
    Circular placement is for display and does not encode a network measurement.
    """
    folder = NETWORKS / "crypto_only"
    nodes = pd.read_csv(folder / "nodes_window_2022-10-29.csv")["id"].tolist()
    edges = pd.read_csv(folder / "edges_window_2022-10-29.csv")
    angles = np.pi / 2 + np.pi / len(nodes) - np.arange(len(nodes)) * (2 * np.pi / len(nodes))
    coordinates = dict(zip(nodes, zip(np.cos(angles), np.sin(angles))))

    fig, axis = plt.subplots(figsize=(5.9, 5.2), layout="constrained")
    highlighted_nodes = {"crypto__BTC", "crypto__ETH"}
    highlighted = None
    for edge in edges.itertuples(index=False):
        if {edge.source, edge.target} == highlighted_nodes:
            highlighted = edge
            continue
        x, y = zip(coordinates[edge.source], coordinates[edge.target])
        axis.plot(x, y, color="#b1bdc6", linewidth=0.6, alpha=0.5)
    if highlighted is None:
        raise ValueError("The saved window lacks the BTC–ETH edge")

    x, y = zip(coordinates[highlighted.source], coordinates[highlighted.target])
    axis.plot(x, y, color=ORANGE, linewidth=2.8, label=f"BTC–ETH correlation: {highlighted.corr:.3f}")
    for asset, (x, y) in coordinates.items():
        color = ORANGE if asset in highlighted_nodes else BLUE
        axis.scatter(x, y, s=31, color=color, zorder=3)
        label = asset.removeprefix("crypto__").removesuffix("-USD")
        axis.text(1.09 * x, 1.09 * y, label, color=color, va="center",
                  ha="left" if x > 0 else "right")
    axis.set(xlim=(-1.45, 1.45), ylim=(-1.18, 1.18), aspect="equal")
    axis.axis("off")
    fig.legend(loc="outside lower center", frameon=False)
    save_figure(fig, output, "03_crypto_window_example.png")


def read_saved_signed_edge_matrix(date: str, expected_nodes: list[str] | None = None):
    """Build a signed adjacency matrix from one saved combined-network window.

    Inputs: data/graph/all/nodes_window_<date>.csv and
    data/graph/all/edges_window_<date>.csv. This reads saved correlations for
    qualifying edges only; it does not estimate or fill in omitted correlations.
    """
    folder = NETWORKS / "all"
    nodes = pd.read_csv(folder / f"nodes_window_{date}.csv")["id"].astype(str).tolist()
    if len(nodes) != len(set(nodes)):
        raise ValueError(f"Duplicate node IDs in the saved {date} node list")
    if expected_nodes is not None and nodes != expected_nodes:
        raise ValueError(f"The saved node order differs between windows for {date}")

    positions = {node: index for index, node in enumerate(nodes)}
    matrix = np.full((len(nodes), len(nodes)), np.nan, dtype=float)
    edges = pd.read_csv(folder / f"edges_window_{date}.csv")
    required = {"source", "target", "corr"}
    if not required.issubset(edges.columns):
        raise ValueError(f"The saved {date} edge file lacks {sorted(required - set(edges.columns))}")
    for edge in edges.itertuples(index=False):
        if edge.source not in positions or edge.target not in positions:
            raise ValueError(f"Unknown endpoint in the saved {date} edge list")
        if edge.source == edge.target:
            raise ValueError(f"Unexpected self-loop in the saved {date} edge list")
        correlation = float(edge.corr)
        if not np.isfinite(correlation) or abs(correlation) < 0.4 - 1e-12:
            raise ValueError(f"The saved {date} edge does not meet the |r| >= 0.4 rule")
        i, j = positions[edge.source], positions[edge.target]
        if np.isfinite(matrix[i, j]):
            raise ValueError(f"Duplicate edge in the saved {date} edge list")
        matrix[i, j] = matrix[j, i] = correlation
    return nodes, matrix


def plot_combined_signed_edge_heatmaps(output: Path) -> None:
    """Compare saved signed edge correlations in the two selected 64-node windows.

    Inputs: data/graph/all/{nodes,edges}_window_2025-03-17.csv and
    data/graph/all/{nodes,edges}_window_2025-04-16.csv. Blank cells are pairs
    without a qualifying saved edge (below threshold or undefined).
    """
    dates = ("2025-03-17", "2025-04-16")
    nodes, before = read_saved_signed_edge_matrix(dates[0])
    after_nodes, after = read_saved_signed_edge_matrix(dates[1], expected_nodes=nodes)
    if len(nodes) != 64 or after_nodes != nodes:
        raise ValueError("The selected combined-network windows must share the same 64 nodes")

    group_names = {
        "crypto": "Crypto",
        "traditional_stocks": "Stocks",
        "market_indices": "Indices",
        "macro_indicators": "Macro",
        "commodities": "Commodities",
    }
    group_spans = []
    start = 0
    current = nodes[0].split("__", 1)[0]
    for index, node in enumerate(nodes[1:], start=1):
        group = node.split("__", 1)[0]
        if group != current:
            group_spans.append((start, index - 1, group_names.get(current, current)))
            start, current = index, group
    group_spans.append((start, len(nodes) - 1, group_names.get(current, current)))
    tick_positions = [(start + end) / 2 for start, end, _ in group_spans]
    tick_labels = [label for _, _, label in group_spans]
    bounds = [end + 0.5 for _, end, _ in group_spans[:-1]]

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eef1f3")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.1), sharex=True, sharey=True,
                             layout="constrained")
    image = None
    for axis, date, matrix in zip(axes, dates, (before, after)):
        image = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-1, vmax=1,
                            interpolation="nearest", aspect="equal")
        axis.set_title(f"Window ending {date}")
        axis.set_xticks(tick_positions, tick_labels, rotation=35, ha="right")
        axis.set_yticks(tick_positions, tick_labels)
        axis.tick_params(axis="both", labelsize=8, length=0)
        for boundary in bounds:
            axis.axhline(boundary, color=INK, linewidth=0.55)
            axis.axvline(boundary, color=INK, linewidth=0.55)
        axis.set_xlim(-0.5, len(nodes) - 0.5)
        axis.set_ylim(len(nodes) - 0.5, -0.5)
    axes[0].set_ylabel("Asset group")
    fig.colorbar(image, ax=axes, shrink=0.82, label="Saved signed Pearson correlation")
    fig.text(0.5, 0.005, "Blank cells: no qualifying edge (|r| < 0.4 or undefined).",
             ha="center", fontsize=8, color=INK)
    save_figure(fig, output, "04_combined_signed_edge_heatmaps.png")


def export_cytoscape_windows(output: Path) -> list[Path]:
    """Convert the saved non_crypto node and edge CSVs for 2025-03-17 and 2025-04-16.

    Node IDs are preserved, including isolates. Edges retain the original
    correlation, weight and distance from each edges_window_<date>.csv.
    """
    import networkx as nx

    sources = NETWORKS / "non_crypto"
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for _, date in CYTOSCAPE_WINDOWS:
        graph = nx.Graph(window_end=date, group="non_crypto")
        with (sources / f"nodes_window_{date}.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                asset = row["id"]
                group, ticker = asset.split("__", 1)
                graph.add_node(asset, ticker=ticker, asset_group=group)

        with (sources / f"edges_window_{date}.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                source, target = row["source"], row["target"]
                if source not in graph or target not in graph:
                    raise ValueError(f"Unknown endpoint in the {date} edge list: {source}, {target}")
                attrs = {column: float(row[column]) for column in ("corr", "weight", "distance")}
                graph.add_edge(source, target, **attrs)

        path = output / f"non_crypto_{date}.graphml"
        nx.write_graphml(graph, path)
        paths.append(path)
        print(f"Saved {path.resolve()}")
    return paths


def cytoscape_request(path, method="GET", payload=None, binary=False):
    """Use the default local Cytoscape Desktop CyREST endpoint."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        f"http://localhost:1234/v1/{path}", data=body, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=45) as response:
        result = response.read()
    return result if binary else json.loads(result) if result else None


def visual_properties(**values):
    return [{"visualProperty": name, "value": value} for name, value in values.items()]


def save_cytoscape_view(endpoint: str, stem: Path, minimum_paths: int, labels: list[str]) -> None:
    """Wait for Cytoscape's chosen style and layout before exporting."""
    for _ in range(20):
        svg = cytoscape_request(f"{endpoint}.svg", binary=True)
        exported_labels = sorted(
            "".join(element.itertext())
            for element in ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")
        )
        if svg.count(b"<path") >= minimum_paths and exported_labels == sorted(labels):
            stem.with_suffix(".svg").write_bytes(svg)
            stem.with_suffix(".png").write_bytes(
                cytoscape_request(f"{endpoint}.png?w=1600", binary=True)
            )
            print(f"Saved {stem.resolve()} as PNG and SVG")
            return
        time.sleep(0.25)
    raise RuntimeError(f"Cytoscape did not render the full view for {stem.name}")


def render_cytoscape_comparison(paths: list[Path], output: Path) -> None:
    """Render two saved GraphML windows with identical node positions and style.

    Node positions depend only on sorted saved IDs. The input graph and metrics
    come from the saved non_crypto window CSVs via export_cytoscape_windows.
    """
    import networkx as nx

    graphs = [nx.read_graphml(path) for path in paths]
    assets = sorted(graphs[0].nodes)
    if any(sorted(graph.nodes) != assets for graph in graphs):
        raise ValueError("The Cytoscape comparison needs the same assets in both windows")
    previous_networks = cytoscape_request("networks")
    style = cytoscape_request("styles", "POST", {
        "title": "Finance window comparison",
        "defaults": visual_properties(
            NETWORK_BACKGROUND_PAINT="#FFFFFF", NODE_SIZE=20,
            NODE_FILL_COLOR=BLUE, NODE_LABEL_COLOR=INK, NODE_LABEL_FONT_SIZE=13,
            EDGE_WIDTH=1, EDGE_TRANSPARENCY=75, EDGE_STROKE_UNSELECTED_PAINT="#63717C",
        ),
        "mappings": [],
    })["title"]
    exports = []
    for (label, date), path, graph in zip(CYTOSCAPE_WINDOWS, paths, graphs):
        query = urlencode({"source": "url", "collection": f"Finance window {date}"})
        imported = cytoscape_request(f"networks?{query}", "POST", [{
            "source_location": path.resolve().as_uri(), "source_method": "GET",
        }])
        network_ids = imported[0].get("networkSUID", [])
        if len(network_ids) != 1:
            raise RuntimeError(f"Cytoscape could not import {path.name}: {imported}")
        network = network_ids[0]
        view = cytoscape_request(f"networks/{network}/views")[0]
        cytoscape_request(f"apply/styles/{quote(style, safe='')}/{network}")
        rows = cytoscape_request(f"networks/{network}/tables/defaultnode/rows")
        node_ids = {row["name"]: row["SUID"] for row in rows}
        if set(node_ids) != set(assets):
            raise ValueError(f"Cytoscape changed the selected node set for {date}")
        edges = cytoscape_request(f"networks/{network}/edges")
        if len(edges) != graph.number_of_edges():
            raise ValueError(f"Cytoscape changed the edge count for {date}")
        if edges and cytoscape_request(f"networks/{network}/edges/{edges[0]}/isDirected"):
            raise ValueError(f"Cytoscape imported an undirected edge as directed for {date}")
        positions = []
        for i, node in enumerate(assets):
            angle = 2 * math.pi * i / len(assets) - math.pi / 2
            positions.append({
                "SUID": node_ids[node],
                "view": visual_properties(
                    NODE_X_LOCATION=480 * math.cos(angle), NODE_Y_LOCATION=480 * math.sin(angle),
                    NODE_LABEL=graph.nodes[node]["ticker"],
                ),
            })
        endpoint = f"networks/{network}/views/{view}"
        cytoscape_request(f"{endpoint}/nodes?bypass=true", "PUT", positions)
        cytoscape_request(f"apply/fit/{network}")
        exports.append((
            endpoint, output / f"{label}_{date}", len(graph) + graph.number_of_edges(),
            [graph.nodes[node]["ticker"] for node in assets],
        ))
    for args in exports:
        save_cytoscape_view(*args)
    if not previous_networks:
        session_path = output / "Non_crypto_before_after.cys"
        cytoscape_request(f"session?{urlencode({'file': str(session_path.resolve())})}", "POST")
        print(f"Saved {session_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--course", choices=("ml", "networks", "all"), default="all")
    cy_options = parser.add_mutually_exclusive_group()
    cy_options.add_argument("--export-cytoscape", action="store_true",
                            help="Export the saved non-crypto windows to GraphML")
    cy_options.add_argument("--render-cytoscape", action="store_true",
                            help="Export GraphML and draw the two windows in running Cytoscape Desktop")
    parser.add_argument("--cytoscape-output-dir", type=Path, default=DEFAULT_CYTOSCAPE_OUTPUT)
    options = parser.parse_args()
    if options.export_cytoscape or options.render_cytoscape:
        paths = export_cytoscape_windows(options.cytoscape_output_dir)
        if options.render_cytoscape:
            render_cytoscape_comparison(paths, options.cytoscape_output_dir)
        return

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": GRAY,
    }):
        if options.course in ("ml", "all"):
            output = options.output_dir / "ml"
            results = parse_results(PHASE_A)
            plot_direction_controls(results, output)
            plot_feature_comparison(results, output)
            plot_volatility_errors(results, output)
            plot_volatility_controls(results, output)
            variance, correlation = read_phase_b()
            plot_pca_explained_variance(variance, output)
            plot_returns_pearson_heatmap(correlation, output)
        if options.course in ("networks", "all"):
            output = options.output_dir / "networks"
            plot_network_metrics(output)
            plot_network_local_structure(output)
            plot_crypto_window_example(output)
            plot_combined_signed_edge_heatmaps(output)

    print(f"Figures saved to {options.output_dir.resolve()}")


if __name__ == "__main__":
    main()
