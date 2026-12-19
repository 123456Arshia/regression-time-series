"""Chronological holdout study with separate replication and sensitivity results."""

import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

PREDICTORS = ["x1", "x2", "x3", "x4", "x5"]


def _stationarity(y: pd.Series) -> dict:
    """Replicate the ADF differencing rule. KPSS is descriptive only."""
    adf, pvalue, lag, *_ = adfuller(y, autolag="AIC")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stat, prob, bandwidth, _ = kpss(y, regression="c", nlags="auto")
    return {
        "n_train": len(y),
        "adf": adf,
        "adf_pvalue": pvalue,
        "adf_lags": lag,
        "d": int(pvalue >= 0.05),
        "kpss": stat,
        "kpss_pvalue": prob,
        "kpss_lags": bandwidth,
        "kpss_note": " ".join(str(w.message).strip() for w in caught),
    }


def _fit(y: pd.Series, x: pd.DataFrame | None, order: tuple, maxiter: int = 50):
    options = {
        "order": order,
        "trend": "c" if order[1] == 0 else "n",
        "enforce_stationarity": False,
        "enforce_invertibility": False,
    }
    if x is None:
        return ARIMA(y, **options).fit(method_kwargs={"maxiter": maxiter})
    return SARIMAX(y, exog=x, **options).fit(maxiter=maxiter, disp=False)


def _search(y: pd.Series, x: pd.DataFrame | None, d: int) -> tuple[dict, pd.DataFrame]:
    """Retain the minimum finite AIC and the minimum among converged candidates."""
    family = "arima" if x is None else "sarimax"
    rows, fits = [], {}
    for p, q in product(range(4), repeat=2):
        order = (p, d, q)
        row = {"family": family, "p": p, "d": d, "q": q, "error": ""}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fit = _fit(y, x, order)
                row.update(
                    aic=fit.aic,
                    n_effective=fit.nobs_effective,
                    converged=fit.mle_retvals["converged"],
                    iterations=fit.mle_retvals["iterations"],
                )
                if np.isfinite(fit.aic):
                    fits[order] = fit
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                row.update(error=str(exc), converged=False, aic=np.nan)
        row["warning"] = ", ".join(sorted({w.category.__name__ for w in caught}))
        rows.append(row)

    converged = [key for key in fits if fits[key].mle_retvals["converged"]]
    if not converged:
        raise RuntimeError(f"No converged {family} model with finite training AIC")

    def aic(key):
        return fits[key].aic

    original, restricted = min(fits, key=aic), min(converged, key=aic)
    for row in rows:
        key = row["p"], d, row["q"]
        row["selected"] = key == original
        row["selected_converged"] = key == restricted
    selected = {family: fits[original], f"{family}_converged": fits[restricted]}
    if x is not None:
        # Same order and starting rule as the original, with a larger iteration budget.
        selected["sarimax_refit"] = _fit(y, x, original, maxiter=500)
    return selected, pd.DataFrame(rows)


def _diagnostics(model, fit) -> dict:
    """Compare original Ljung–Box checks with checks adjusted for fitted ARMA terms."""
    p, _, q = fit.model.order
    resid = pd.Series(fit.resid)
    burn = fit.loglikelihood_burn
    innovations = fit.filter_results.standardized_forecasts_error[0, burn:]
    stats = {
        "model": model,
        "n": len(resid),
        "mean": resid.mean(),
        "std": resid.std(),
        "skew": resid.skew(),
        "excess_kurtosis": resid.kurt(),
        "durbin_watson": durbin_watson(resid),
        "burn": burn,
        "min_ar_root_modulus": min(abs(fit.arroots), default=np.nan),
        "min_ma_root_modulus": min(abs(fit.maroots), default=np.nan),
    }
    for label, sample, df in (("raw", resid, 0), ("adjusted", innovations, p + q)):
        lb = acorr_ljungbox(sample, lags=[10, 20], model_df=df, return_df=True)
        for lag, value in lb.lb_pvalue.items():
            stats[f"lb_{label}_pvalue_{lag}"] = value
    return stats


def _metrics(actual, predicted, interval=None) -> dict:
    """Errors use prediction minus observation. Near-zero denominators are omitted."""
    error = predicted - actual
    magnitude = abs(actual)
    total = magnitude + abs(predicted)
    scores = {
        "rmse": np.sqrt(np.mean(error**2)),
        "mae": abs(error).mean(),
        "bias": error.mean(),
        "mape_pct": 100 * (abs(error) / magnitude.where(magnitude >= 1e-8)).mean(),
        "smape_pct": 200 * (abs(error) / total.where(total >= 1e-8)).mean(),
    }
    if interval is not None:
        lower, upper = interval
        scores["coverage_95"] = actual.between(lower, upper).mean()
        scores["mean_width_95"] = (upper - lower).mean()
    return scores


def run_forecast(df: pd.DataFrame, output_dir: Path) -> None:
    """Write training diagnostics, grid search, predictions and holdout metrics.

    The fixed-origin models have no access to held-out outcomes. OLS and SARIMAX
    condition on observed test predictors. Only naive_rolling updates with each y.
    The interaction specification is an exploratory check from the regression study.
    """
    if not df.time.is_monotonic_increasing or df.time.duplicated().any():
        raise ValueError("Expected strictly increasing time")
    if not np.isfinite(df[["y", *PREDICTORS]].to_numpy()).all():
        raise ValueError("Expected complete, finite outcomes and predictors")

    df = df.reset_index(drop=True)
    cut = int(0.8 * len(df))
    train_y = df.y.iloc[:cut].astype(float)
    x = df[PREDICTORS].astype(float)
    train_x, test_x = x.iloc[:cut], x.iloc[cut:]
    stationarity = _stationarity(train_y)
    dynamic, grids = {}, []
    for exog in (None, train_x):
        fits, grid = _search(train_y, exog, stationarity["d"])
        dynamic.update(fits)
        grids.append(grid)

    predictions = df.iloc[cut:][["time", "y"]].copy()
    predictions["mean"] = train_y.mean()
    predictions["last"] = train_y.iloc[-1]
    metadata = {"mean": {}, "last": {}}
    intervals, diagnostics, coefficients = {}, [], []
    designs = {"ols": x, "ols_interaction": x.assign(x3_x5=x.x3 * x.x5)}
    for key, design in designs.items():
        design = add_constant(design, has_constant="add")
        fit = OLS(train_y, design.iloc[:cut]).fit()
        predictions[key] = fit.predict(design.iloc[cut:])
        metadata[key] = {"aic": fit.aic}
        coefficients.append(fit.params.rename(key))

    for key, fit in dynamic.items():
        exog = test_x if key.startswith("sarimax") else None
        forecast = fit.get_forecast(steps=len(test_x), exog=exog)
        predictions[key] = forecast.predicted_mean
        lower, upper = forecast.conf_int(alpha=0.05).to_numpy().T
        predictions[f"{key}_lower"] = lower
        predictions[f"{key}_upper"] = upper
        intervals[key] = lower, upper
        metadata[key] = {
            "order": str(fit.model.order),
            "converged": fit.mle_retvals["converged"],
            "iterations": fit.mle_retvals["iterations"],
            "aic": fit.aic,
        }
        coefficients.append(fit.params.rename(key))
        diagnostics.append(_diagnostics(key, fit))

    # One-step persistence is a different protocol from the fixed "last" baseline.
    predictions["naive_rolling"] = df.y.shift(1).iloc[cut:]
    metadata["naive_rolling"] = {}
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("At least one forecast or prediction interval is non-finite")

    rows = []
    for key, params in metadata.items():
        scores = _metrics(predictions.y, predictions[key], intervals.get(key))
        rows.append(
            {
                "model": key,
                "protocol": "rolling" if key == "naive_rolling" else "fixed",
                "uses_test_x": key.startswith(("ols", "sarimax")),
                **params,
                **scores,
            }
        )

    tables = {
        "metrics": pd.DataFrame(rows),
        "predictions": predictions,
        "grid": pd.concat(grids, ignore_index=True),
        "stationarity": pd.DataFrame([stationarity]),
        "coefficients": pd.concat(coefficients, axis=1).rename_axis("term").reset_index(),
        "diagnostics": pd.DataFrame(diagnostics),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
