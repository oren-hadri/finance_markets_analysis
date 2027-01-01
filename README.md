# Market co-movement and cryptocurrency forecasting

**Oren Hadri · Fall 2026**

How much can we predict about tomorrow's market from the way assets move together today? I studied two parts of this question using daily financial data. I mapped how market relationships changed over time and tested how well past prices and trading activity predicted future returns and volatility.

The most surprising result came from a control experiment. **XGBoost beat a simple volatility forecast by a larger margin on random returns than on real cryptocurrency returns** at the 14-day horizon. The control changed how I interpreted the apparent forecasting gain.

| Study | Report | Presentation |
| --- | --- | --- |
| Predicting cryptocurrency direction and volatility | [PDF](papers/crypto-forecasting.pdf) | [PowerPoint](papers/crypto-forecasting.pptx) |
| Correlation networks in crypto and traditional finance | [PDF](papers/market-networks.pdf) | [PowerPoint](papers/market-networks.pptx) |

## What does beating a baseline tell us?

In Phase A, I tested forecasts for 16 cryptocurrencies at 3, 7 and 14 days. I trained on earlier observations and left a gap before the test period. I repeated the comparison on random returns with constant volatility and on data with a deliberately added signal.

| Forecast horizon | Reduction in mean absolute error on real returns | Reduction on pure noise |
| --- | ---: | ---: |
| 3 days | 14.9% | 12.4% |
| 14 days | 27.2% | 34.9% |

Both columns compare XGBoost with a forecast that carries the previous seven days' volatility forward. Even when underlying volatility is constant, a seven-day estimate fluctuates by chance. A model can reduce error by predicting a more stable value. The improvement alone therefore gives limited evidence that the model anticipates changes in market volatility.

![Volatility forecast errors compared across real and simulated returns](src/machine_learning/results/figures/04_volatility_controls.png)

For direction, I measured how often the model ranked a positive return above a non-positive one. At 14 days, XGBoost scored 0.54 AUC on real returns, close to the chance level of 0.50. With an added pattern it reached 0.659. The experiment could detect that particular signal.

[Phase A results](src/machine_learning/results/simulation_a.md) · [Forecasting code](src/machine_learning/data_preprocess.py) · [Direction controls](src/machine_learning/results/figures/01_direction_controls.png)

## How did the market network change?

I compared 64 financial and economic series across 48 windows of 30 observations each. Two series shared a link when the absolute Pearson correlation of their daily changes reached 0.4. I kept isolated nodes so each window included the same set of possible pairs.

| Combined network | March 17, 2025 | April 16, 2025 |
| --- | ---: | ---: |
| Links | 485 | 845 |
| Share of possible links | 24.1% | 41.9% |
| Modularity | 0.362 | 0.215 |
| Communities | 5 | 3 |

In the April window, more pairs crossed the threshold and the boundaries between groups were less distinct. These snapshots describe how relationships changed. They leave the cause open.

[Network construction and metrics](src/network_analysis/generate_graph_data.py) · [Network report](papers/market-networks.pdf)

## How the studies connect

In a separate analysis of 13 cryptocurrencies from October 2022 to July 2025, the first principal component explained about 68% of daily return variance. In other words, a single shared pattern captured much of the movement across coins. Adding more coins on the same dates can therefore add overlapping information.

The network study describes relationships within each window. The forecasting study tests performance on later dates. Whether network measures improve those forecasts remains an open question.

[Correlation and PCA code](src/machine_learning/simulation_B_2_correlation.py) · [Saved estimates and figures](src/machine_learning/results/simulation_B_2/)

## Working with the repository

Use Python 3.13 or later. From the repository root, install the dependencies in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The [data collection code](src/data_downloader/) and [main script](main.py) cover the shared data pipeline. Local market data and network outputs under `data/` are excluded from Git. The [figure script](scripts/generate_report_figures.py) reads saved outputs, including local network files, and writes to `data/report_figures/`.

For the submitted results, use the reports and archived outputs above. The current forecasting code excludes USDT, USDC and POL. Reproducing the original Phase A sample requires restoring those three coins and using the original data snapshot.
