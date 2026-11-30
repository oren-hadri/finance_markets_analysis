# correlation and PCA
# Compare daily-return and seven-day volatility correlations
# Correlation analysis of 16 coins

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT = PROJECT_DIR / "data/normalized/merged_returns.csv"
OUTPUT = Path(__file__).resolve().parent / "results/simulation_B_2"
TRAIN_SHARE = 0.70
WINDOWS = (30, 90)


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=200)
    plt.close(fig)


def heatmap(corr, title, name, method):
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(value) > 0.65 else "black")
    ax.set_title(title + " - training data")
    fig.colorbar(image, ax=ax, label=method.title() + " correlation", shrink=0.8)
    save_plot(fig, name)


def correlation_tables(datasets):
    rows = []
    for name, data in datasets.items():
        for method in ("pearson", "spearman"):
            corr = data.corr(method=method)
            corr.to_csv(OUTPUT / f"{name}_{method}_correlation.csv")
            heatmap(corr, f"{name.replace('_', ' ').title()} / {method.title()}",
                    f"{name}_{method}_heatmap.png", method)
            values = corr.to_numpy()
            pairs = values[np.triu_indices(len(corr), k=1)]
            rows.append({"data": name, "method": method,
                         "mean_pairwise_correlation": pairs.mean(),
                         "effective_dimension": len(corr)**2 / np.square(values).sum()})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "correlation_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


def rolling_correlations(datasets):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, (name, data) in zip(axes, datasets.items()):
        # Reinsert missing dates, so 30 days never means 30 scattered rows.
        daily = data.asfreq("D")
        summary = pd.DataFrame(index=daily.index)
        for window, color in zip(WINDOWS, ("#245A81", "#D59B35")):
            pairs = pd.DataFrame({
                f"{a} / {b}": daily[a].rolling(f"{window}D", min_periods=window)
                                   .corr(daily[b])
                for a, b in combinations(daily.columns, 2)
            }).replace([np.inf, -np.inf], np.nan).clip(-1, 1)
            pairs.to_csv(OUTPUT / f"{name}_rolling_{window}d_pairs.csv")
            # Compare the same pairs at each date; flat or missing windows stay NaN.
            complete = pairs.notna().all(axis=1)
            mean = pairs.mean(axis=1).where(complete)
            low = pairs.quantile(0.10, axis=1).where(complete)
            high = pairs.quantile(0.90, axis=1).where(complete)
            summary[f"mean_{window}d"] = mean
            summary[f"p10_{window}d"] = low
            summary[f"p90_{window}d"] = high
            summary[f"valid_pairs_{window}d"] = pairs.notna().sum(axis=1)
            ax.plot(mean.index, mean, color=color, label=f"{window}-day mean")
            ax.fill_between(mean.index, low, high, color=color, alpha=0.12)
        summary.to_csv(OUTPUT / f"{name}_rolling_summary.csv")
        ax.set(title=name.replace("_", " ").title(), ylabel="Pearson correlation",
               ylim=(-1, 1))
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.legend(loc="lower left")
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Rolling correlations - shading shows 10-90% of pairs, not a CI")
    save_plot(fig, "rolling_correlations.png")


def pca_analysis(returns):
    # Scale first, so highly volatile coins do not dominate just by their units.
    # Fit only on training data. Refit inside each fold if PC1 becomes a feature.
    scaled = StandardScaler().fit_transform(returns)
    pca = PCA(svd_solver="full")
    scores = pca.fit_transform(scaled)
    ratio = pca.explained_variance_ratio_
    cumulative = ratio.cumsum()
    labels = [f"PC{i + 1}" for i in range(len(ratio))]
    weights = pd.DataFrame(pca.components_.T, index=returns.columns, columns=labels)
    # PCA signs are arbitrary; keep the first market component easy to compare.
    if weights["PC1"].sum() < 0:
        weights["PC1"] *= -1
        scores[:, 0] *= -1
    weights.to_csv(OUTPUT / "pca_weights.csv")
    pd.DataFrame(scores, index=returns.index, columns=labels).to_csv(
        OUTPUT / "pca_scores_descriptive.csv")
    pd.DataFrame({"component": labels, "explained_variance_ratio": ratio,
                  "cumulative_ratio": cumulative}).to_csv(
        OUTPUT / "pca_explained_variance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(1, len(ratio) + 1)
    axes[0].bar(x, 100 * ratio, color="#245A81")
    axes[0].set(title="Variance explained by each component",
                xlabel="Principal component", ylabel="Explained variance (%)")
    axes[1].plot(x, 100 * cumulative, marker="o", color="#4A8E7C")
    axes[1].axhline(90, color="gray", linestyle="--", label="90%")
    axes[1].set(title="Cumulative explained variance", xlabel="Number of components",
                ylabel="Explained variance (%)", ylim=(0, 101))
    axes[1].legend()
    save_plot(fig, "pca_explained_variance.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    weights["PC1"].sort_values().plot.barh(ax=ax, color="#245A81")
    ax.set(title="PC1 weights on standardized daily returns", xlabel="Component weight")
    ax.axvline(0, color="gray", linewidth=0.7)
    save_plot(fig, "pca_first_component_weights.png")
    print(f"PC1 explains {100 * ratio[0]:.1f}% of standardized return variance")
    print(f"Components needed for 90%: {np.searchsorted(cumulative, 0.90) + 1}")
    print(f"PCA effective dimension: {1 / np.square(ratio).sum():.2f}")


def main():
    # Laod daily log returns. Never fill missing returns with zero.
    returns = pd.read_csv(INPUT, index_col=0, parse_dates=True).sort_index()
    returns = returns.filter(regex=r"^crypto_").replace([np.inf, -np.inf], np.nan)
    if returns.index.has_duplicates:
        raise ValueError("Duplicate dates in the input")
    # POL is excluded because its shorter available history would substantially reduce the number of shared observations across all coins.
    returns = returns.drop(columns=["crypto__POL28321-USD"])
    # we will remove also the stablecoins from the correlation analysis, as they have negative correlation with the other coins and skew the results. The stablecoins are: USDT, USDC
    returns = returns.drop(columns=["crypto__USDT", "crypto__USDC"])
    returns = returns.dropna(how="all").asfreq("D")

    if returns.shape[1] != 16-1-2:
        raise ValueError(f"Expected 13 coins, found {returns.shape[1]}")

    # Standalone 70/30 split, not the exact Simulation A split.
    # Keep the test period out of this exploratory analysis.
    train = returns.iloc[:int(len(returns) * TRAIN_SHARE)]
    volatility = train.rolling(7, min_periods=7).std().dropna()
    #print(volatility.isna().sum().sort_values(ascending=False))

    train = train.loc[volatility.index]
    if len(train) < max(WINDOWS):
        raise ValueError("Need at least 90 common training observations")
    if (train.std() == 0).any() or (volatility.std() == 0).any():
        raise ValueError("A constant series has undefined correlation")

    # Use the same comon observations for both matrices and PCA.
    names = {c: c.removeprefix("crypto__").removesuffix("-USD") for c in train}
    train, volatility = train.rename(columns=names), volatility.rename(columns=names)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    details = (f"Training observations: {len(train)}\n"
               f"Dates: {train.index.min().date()} to {train.index.max().date()}\n"
               f"Coins: {', '.join(train.columns)}\n"
               "Common complete observations; no imputation.\n"
               "Rolling windows require complete calendar days for every pair.\n"
               "Stablecoins are included; interpret their correlations separately.\n")
    (OUTPUT / "analysis_scope.txt").write_text(details, encoding="utf-8")
    print(details)
    datasets = {"daily_returns": train, "volatility_7d": volatility}
    correlation_tables(datasets)
    rolling_correlations(datasets)
    pca_analysis(train)
    print("Seven-day volatility windows overlap; this can affect persistence.")
    print("Effective dimension measures linear redundancy, not independant samples.")
    print("PCA scores are descriptive; do not reuse their full-sample fit in CV.")
    print("For confidence intervals, resample date blocks jointly across coins.")
    print(f"Saved tables and graphs in {OUTPUT}")


if __name__ == "__main__":
    main()
