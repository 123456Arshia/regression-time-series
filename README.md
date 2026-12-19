# Regression and Time-Series Forecasting

**Arshia Taghavinejad** · Amirkabir University of Technology · Regression coursework, February 2026

[![Reproduce study](https://github.com/123456Arshia/regression-time-series/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/123456Arshia/regression-time-series/actions/workflows/reproduce.yml)

[Regression report (PDF)](docs/regression-report.pdf) · [Methods and interpretation](docs/methods.md) · [Regression notebook](notebooks/01_regression.ipynb) · [Forecasting notebook](notebooks/02_forecasting.ipynb) · [Data](data/README.md)

**How much does a series’ history add when five predictors are already available?** On the final 52 observations, modeling serial dependence alongside the predictors reduced root mean squared error (RMSE) from **1.57 to 1.54**. The improvement was small, varied with the fitting procedure and came from a single test window.

![Observed outcomes against three sets of original predictions. ARIMA returns toward the mean while the OLS and SARIMAX paths track one another closely.](results/figures/holdout.png)

## What was compared?

All models used observations 0–207 for fitting. The table reports errors on 208–259 in the original units of the response. No model in this table received new outcomes during the test window.

| Model | Inputs for prediction | RMSE | MAE |
|:--|:--|--:|--:|
| Training mean | Past outcomes | 2.153 | 1.533 |
| ARIMA(3,0,2) | Past outcomes | 2.220 | 1.583 |
| Additive OLS | Five observed predictors | 1.574 | 1.300 |
| SARIMAX(3,0,3) | Past outcomes and five observed predictors | 1.544 | 1.257 |

The [archived predictions](data/original_predictions.csv) reproduce these [scores](results/original_scores.csv). The training mean slightly outperformed ARIMA. **OLS and SARIMAX both use the actual predictor values in the test window.** Their scores describe conditional prediction. The data do not specify whether these predictors would have been available 52 steps in advance.

The original SARIMAX fit raised a convergence warning. In a [fresh run](results/forecast/metrics.csv), allowing more iterations gave RMSE **1.542**. Restricting the original search to models that converged within 50 iterations gave **1.569**. The latter is close to additive OLS. See the [order search and stability checks](docs/methods.md#order-selection-and-convergence).

## What the regression diagnostics revealed

The association between `x3` and the response changes with `x5`. Including their product increased adjusted R² from **0.335 to 0.465** on the same 260 rows. The [report](docs/regression-report.pdf) also considers a shifted-log fit after excluding 17 influential observations. Its adjusted R² of 0.573 describes a different response and sample.

A separate OLS specification from §5.6.1 of the report includes the interaction. Refitting it on the first 208 observations reproduced **1.283 RMSE** on the last 52. The interaction was explored using the full series, so this is an exploratory comparison. It was outside the original forecasting benchmark.

![The fitted slope of x3 changes sign as x5 increases. OLS with the interaction has lower RMSE than additive OLS in four later time blocks.](results/figures/interaction.png)

The figure shows two [follow-up analyses](docs/methods.md#follow-up-analyses). The intervals describe uncertainty in fitted associations. The four blocks show how the size of the prediction gain varied over time.

## Reproduce the study

Use Python 3.12. The data are included. From a terminal on macOS or Linux, run

```bash
git clone https://github.com/123456Arshia/regression-time-series.git
cd regression-time-series
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,notebooks]"
python -m regression_ts --archive-only
python -m regression_ts
python -m pytest -q
python scripts/run_notebooks.py
```

The first analysis command checks the input and scores the archived predictions without fitting models. The second rebuilds tables and figures in `build/results/`. The notebook runner starts a new kernel for each notebook and saves executed copies in `build/notebooks/`. The [published tables](results/) stay unchanged.

| To inspect | Source | Evidence |
|:--|:--|:--|
| Model selection, linear contrasts, HC3 intervals and influence | [Regression](src/regression_ts/regression.py) | [Estimates and diagnostics](results/regression/) |
| Training-only order search, optimizer warnings and prediction intervals | [Forecasting](src/regression_ts/forecast.py) | [Grid](results/forecast/grid.csv) · [Predictions](results/forecast/predictions.csv) |
| Conditional slopes and expanding windows | [Sensitivity analysis](src/regression_ts/sensitivity.py) | [Slopes](results/sensitivity/slopes.csv) · [Block scores](results/sensitivity/scores.csv) |
| Numerical checks and tests for use of future outcomes | [Tests](tests/) | [Reproduction workflow](https://github.com/123456Arshia/regression-time-series/actions/workflows/reproduce.yml) |

## Project history

The February project comprised a regression report, a regression notebook and a time-series extension. This release preserves the report, replaces a student-number filename on page 35 and provides portable editions of both notebooks. Repository preparation used AI assistance for refactoring, documentation, tests, figures and follow-up analyses. The [methods note](docs/methods.md) distinguishes the original evidence from the additions.

For attribution, see [CITATION.cff](CITATION.cff).
