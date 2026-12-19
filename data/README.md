# Data and provenance

The [course dataset](project_regression_diagnostics_data.csv) contains 260 complete numerical observations. It was supplied for a regression project at Amirkabir University of Technology and is shared here with the project author's confirmation. The original CSV is byte-for-byte unchanged. No separate license is asserted for this dataset.

| Field | Meaning | Treatment |
|:--|:--|:--|
| `time` | Ordered integer from 0 to 259 | Establishes sequence and split boundaries |
| `y` | Continuous response, ranging from −7.97 to 13.96 | Target for estimation and scoring |
| `x1` through `x5` | Five numeric predictors with unspecified units | Used at the corresponding index in conditional predictions |

The source gives no physical time interval, calendar origin, domain labels, release times or data-generating mechanism. Negative responses rule out a direct log transform. The forecasting study retains the original scale. No rows are removed, imputed or shuffled for forecasting.

The [loader](../src/regression_ts/data.py) checks column order, finite values, the complete index sequence and the SHA-256 digest below.

```text
c644c30f8fbc1b733fe018ee83f8c6a8eb760a075281cd84222252e3e910135e
```

## Archived forecasts

[original_predictions.csv](original_predictions.csv) preserves the saved point predictions from the February time-series notebook. It is a reference for scoring and never enters estimation. The three original exports were joined by position after checking that their 52 response values agreed. The original notebook assigned artificial calendar dates starting on January 1, 2000. The archive restores indices 208–259 from the input.

| Archive column | Original export | Original field |
|:--|:--|:--|
| `y` | All three exports | `y_actual` |
| `mean` | `10_baseline_test_predictions.csv` | `Mean` |
| `ols` | `10_baseline_test_predictions.csv` | `OLS (y ~ x1+x2+x3+x4+x5)` |
| `arima` | `12_arima_test_forecast.csv` | `y_pred` |
| `sarimax` | `14_sarimax_test_forecast.csv` | `y_pred` |

Run `python -m regression_ts --archive-only` at the repository root to verify target alignment and recover the original RMSE, MAE and signed bias. The full run saves independently fitted predictions in `build/results/forecast/predictions.csv`.
