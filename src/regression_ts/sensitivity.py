"""Post-project analyses. Neither function participates in the original model search."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import FEATURES


def conditional_slopes(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate d E[y|X] / d x3 at observed x5 quantiles with pointwise HC3 intervals."""
    design = sm.add_constant(df[FEATURES]).assign(product=df.x3 * df.x5)
    fit = sm.OLS(df.y, design).fit(cov_type="HC3", use_t=True)
    quantiles = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    x5 = df.x5.quantile(quantiles).to_numpy()
    contrasts = np.zeros((len(x5), design.shape[1]))
    contrasts[:, design.columns.get_loc("x3")] = 1
    contrasts[:, design.columns.get_loc("product")] = x5
    tests = fit.t_test(contrasts)
    lower, upper = tests.conf_int().T
    return pd.DataFrame(
        {
            "quantile": quantiles,
            "x5": x5,
            "slope": tests.effect,
            "hc3_se": tests.sd,
            "ci_low": lower,
            "ci_high": upper,
        }
    )


def expanding_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Four disjoint 26-step blocks, all conditional on contemporaneous X.

    Keep the fitted OLS coefficients fixed while varying the residual forecast.
    Each AR(1) coefficient uses training residuals only, without a second intercept.
    """
    design = sm.add_constant(df[FEATURES], has_constant="add")
    blocks = []
    for start in range(156, 260, 26):
        end = start + 26
        block = df.iloc[start:end][["time", "y"]].copy()
        block["train_end"] = start - 1
        block["horizon"] = np.arange(1, 27)
        for name, x in [
            ("additive", design),
            ("interaction", design.assign(product=df.x3 * df.x5)),
        ]:
            fit = sm.OLS(df.y.iloc[:start], x.iloc[:start]).fit()
            residual = fit.resid.to_numpy()
            rho = (residual[1:] @ residual[:-1]) / (residual[:-1] @ residual[:-1])
            block[name] = fit.predict(x.iloc[start:end])
            block[f"{name}_rho"] = rho
            block[f"{name}_ar1"] = block[name] + residual[-1] * rho**block.horizon
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def block_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start, block in [*predictions.groupby("train_end"), ("pooled", predictions)]:
        for model in ("additive", "additive_ar1", "interaction", "interaction_ar1"):
            errors = block[model] - block.y
            rows.append(
                {
                    "train_end": start,
                    "n": len(block),
                    "model": model,
                    "rmse": np.sqrt(np.mean(errors**2)),
                    "mae": np.mean(abs(errors)),
                }
            )
    return pd.DataFrame(rows)


def run_sensitivity(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    conditional_slopes(df).to_csv(output_dir / "slopes.csv", index=False)
    predictions = expanding_predictions(df)
    predictions.to_csv(output_dir / "blocks.csv", index=False)
    block_scores(predictions).to_csv(output_dir / "scores.csv", index=False)
