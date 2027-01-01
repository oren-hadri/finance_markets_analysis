# Market co-movement and cryptocurrency forecasting

**Oren Hadri · Fall 2026**

| Study | Report | Presentation |
| --- | --- | --- |
| Predicting cryptocurrency direction and volatility | [PDF](crypto-forecasting.pdf) | [PowerPoint](crypto-forecasting.pptx) |
| Correlation networks in crypto and traditional finance | [PDF](market-networks.pdf) | [PowerPoint](market-networks.pptx) |

[Forecasting code](src/machine_learning/data_preprocess.py) · [Network construction](src/network_analysis/generate_graph_data.py) · [Saved results](src/machine_learning/results/simulation_a.md) · [Figure generation](scripts/generate_report_figures.py)

**Can a model beat a volatility benchmark even when there is no change in underlying volatility to predict?** In my 14-day experiment, XGBoost reduced forecast error by **27.2% on cryptocurrency returns** and **34.9% on pure noise**. The control exposed a weakness in how I was evaluating the forecast.

![XGBoost error reduction relative to trailing seven-day volatility](src/machine_learning/results/figures/04_volatility_controls.png)

*Each bar shows the percentage reduction in mean absolute error relative to the same seven-day rule. Higher bars mean a larger improvement. Blue shows market data, orange shows random returns, and green shows random returns with an added trend.*

[Forecasting experiment](#what-does-beating-a-baseline-tell-us) · [Market networks](#how-did-the-market-network-change) · [Shared movement](#how-the-studies-connect) · [Code and data](#working-with-the-repository)

## Research design

I used daily market observations to ask two questions. Which assets moved together within a given period? How much did information available at the time tell us about what happened next?

```mermaid
flowchart TD
    A[Daily market data] --> B[64 financial and economic series]
    A --> C[16 cryptocurrencies in Phase A]
    B --> D[Correlations within 30-observation windows]
    D --> E[Compare links and communities over time]
    C --> F[Train on earlier dates and test on later dates]
    G[Random returns with and without an added signal] --> F
    F --> H[Compare direction and volatility against baselines]
```

The two studies share data preparation. The forecasting models used historical market features. Testing network features as predictors is a separate research question.

## What does beating a baseline tell us?

In Phase A, I tested forecasts for 16 cryptocurrencies at 3, 7 and 14 days. I trained on earlier observations and left a gap before the test period. I repeated the comparison on random returns with constant volatility and on data with a deliberately added signal.

| Forecast horizon | Reduction in mean absolute error on real returns | Reduction on pure noise |
| --- | ---: | ---: |
| 3 days | 14.9% | 12.4% |
| 14 days | 27.2% | 34.9% |

Both columns compare XGBoost with a forecast that carries the previous seven days' volatility forward. Even when underlying volatility is constant, a seven-day estimate fluctuates by chance. A model can reduce error by predicting a more stable value. The improvement alone therefore gives limited evidence that the model anticipates changes in market volatility.

### Could the models detect a known signal?

For direction, I measured how often the model ranked a positive return above a non-positive one. At 14 days, XGBoost scored 0.54 AUC on real returns, close to the chance level of 0.50. With an added pattern it reached 0.659. The experiment could detect that particular signal.

![Direction AUC for real returns, noise and a simulated trend](src/machine_learning/results/figures/01_direction_controls.png)

The direction comparison above uses six features. Adding RSI, normalized ATR and normalized trading volume gave mixed results across horizons. [Compare the six- and nine-feature models](src/machine_learning/results/figures/02_feature_comparison.png).

[Phase A results](src/machine_learning/results/simulation_a.md) · [Forecasting code](src/machine_learning/data_preprocess.py) · [Direction controls](src/machine_learning/results/figures/01_direction_controls.png)

## How did the market network change?

I compared 64 financial and economic series across 48 windows of 30 observations each. Two series shared a link when the absolute Pearson correlation of their daily changes reached 0.4. I kept isolated nodes so each window included the same set of possible pairs.

![Density, modularity and communities across 48 windows](docs/figures/01_group_metrics_over_time.png)

*Read the panels from top to bottom. The crypto network consistently had a larger share of possible links. The non-crypto network generally had more distinct groups, reflected in higher modularity. The two groups differ in size and trading calendars.*

### Two windows with the same 64 nodes

![Signed correlations in March and April 2025](docs/figures/04_combined_signed_edge_heatmaps.png)

*Each cell represents a pair of series. Red shows positive correlations and blue shows negative correlations. Blank cells indicate a pair below the cutoff or an undefined correlation. The larger red areas in April show where more series moved together.*

| Combined network | March 17, 2025 | April 16, 2025 |
| --- | ---: | ---: |
| Links | 485 | 845 |
| Share of possible links | 24.1% | 41.9% |
| Modularity | 0.362 | 0.215 |
| Communities | 5 | 3 |

In the April window, more pairs crossed the threshold and the boundaries between groups were less distinct. These snapshots describe how relationships changed. They leave the cause open.

[Network construction and metrics](src/network_analysis/generate_graph_data.py) · [Network report](market-networks.pdf)

## How the studies connect

In a separate analysis of 13 cryptocurrencies from October 2022 to July 2025, the first principal component explained about 68% of daily return variance. In other words, a single shared pattern captured much of the movement across coins. Adding more coins on the same dates can therefore add overlapping information.

![Variance explained by individual and cumulative principal components](src/machine_learning/results/simulation_B_2/pca_explained_variance.png)

*The left panel shows the share explained by each component. The right panel adds those shares together. This calculation uses all correlations, so it gives a second view of co-movement without choosing a cutoff for links.*

The network study describes relationships within each window. The forecasting study tests performance on later dates. Whether network measures improve those forecasts remains an open question.

[Correlation and PCA code](src/machine_learning/simulation_B_2_correlation.py) · [Saved estimates and figures](src/machine_learning/results/simulation_B_2/)

## Working with the repository

Use Python 3.13 or later. From the repository root, install the dependencies in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The [downloader](src/data_downloader/downloader.py) and [preparation script](src/data_downloader/prepare_data.py) cover the shared data pipeline. The forecasting imports also require `python -m pip install scikit-learn xgboost`. On macOS, XGBoost may require `brew install libomp`.

| Task | Source | Evidence available here |
| --- | --- | --- |
| Inspect model comparisons | [Forecasting](src/machine_learning/data_preprocess.py) | [Saved run log](src/machine_learning/results/simulation_a.md) |
| Inspect shared movement | [Correlation and PCA](src/machine_learning/simulation_B_2_correlation.py) | [Component weights](src/machine_learning/results/simulation_B_2/pca_weights.csv) |
| Inspect graph definitions | [Graph construction](src/network_analysis/generate_graph_data.py) | [Published figures](docs/figures/) |

Local market data and network outputs under `data/` are excluded from Git. The [figure script](scripts/generate_report_figures.py) reads saved outputs, including local network files, and writes to `data/report_figures/`.

For the submitted results, use the reports and archived outputs above. The current forecasting code excludes USDT, USDC and POL. Reproducing the original Phase A sample requires restoring those three coins and using the original data snapshot.
