"""Reproduce the explanatory OLS study, including its influence sensitivity analysis.

All fits here use the study sample or a data-dependent subset. Keep this workflow
separate from model estimation for the chronological holdout.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.formula.api import ols
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan, normal_ad
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from .data import FEATURES, validate

CONTRASTS = ("x1 - x2 = 0", "x3 + x4 = 0", "x1 + x2 + x5 = 0")
INTERACTION = "x1 + x2 + x3_c + x4 + x5_c + x3_c:x5_c"


def _select_main_effects(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Traverse the main-effects models, accepting AIC decreases larger than 1e-6."""
    summaries, steps = [], []
    selected_by_method = {}

    def aic(terms):
        rhs = " + ".join(terms) or "1"
        return ols(f"y ~ {rhs}", data=df, missing="raise").fit().aic

    for method in ("forward", "backward", "stepwise"):
        selected = list(FEATURES) if method == "backward" else []
        current = aic(selected)
        while True:
            changed = False
            # In the stepwise search a removal is considered after each addition.
            if method != "backward":
                additions = [(aic(selected + [x]), x) for x in FEATURES if x not in selected]
                if additions:
                    score, term = min(additions)
                    if score < current - 1e-6:
                        selected.append(term)
                        current = score
                        steps.append((method, "add", term, score))
                        changed = True
            if method == "backward" or (method == "stepwise" and len(selected) > 1):
                removals = [(aic([x for x in selected if x != t]), t) for t in selected]
                if removals:
                    score, term = min(removals)
                    if score < current - 1e-6:
                        selected.remove(term)
                        current = score
                        steps.append((method, "remove", term, score))
                        changed = True
            if not changed:
                break
        selected_by_method[method] = selected
        summaries.append((method, ", ".join(selected), current))
    return (
        pd.DataFrame(summaries, columns=["method", "selected_predictors", "aic"]),
        pd.DataFrame(steps, columns=["method", "action", "predictor", "aic"]),
        selected_by_method["stepwise"],
    )


def _influence(name: str, fit: RegressionResultsWrapper) -> pd.DataFrame:
    """Screen once, using externally studentized residuals and p including the intercept."""
    n = int(fit.nobs)
    p = int(fit.df_model) + 1
    frame = fit.get_influence().summary_frame()[["student_resid", "hat_diag", "cooks_d"]]
    flags = (frame.student_resid.abs() > 3) | (frame.hat_diag > 2 * p / n) | (frame.cooks_d > 4 / n)
    return frame.assign(
        model=name,
        time=fit.model.data.frame["time"],
        fitted=fit.fittedvalues,
        residual=fit.resid,
        flagged=flags,
    )[["model", "time", "fitted", "residual", "student_resid", "hat_diag", "cooks_d", "flagged"]]


def _coefficients(name: str, fit: RegressionResultsWrapper) -> pd.DataFrame:
    """Conventional and heteroskedasticity-consistent t intervals at nominal 95%."""
    hc3 = fit.get_robustcov_results(cov_type="HC3", use_t=True)
    low, high = fit.conf_int().to_numpy().T
    hc3_low, hc3_high = hc3.conf_int().T
    return pd.DataFrame(
        {
            "model": name,
            "term": fit.model.exog_names,
            "estimate": fit.params.to_numpy(),
            "std_err": fit.bse.to_numpy(),
            "pvalue": fit.pvalues.to_numpy(),
            "ci_low": low,
            "ci_high": high,
            "hc3_std_err": hc3.bse,
            "hc3_pvalue": hc3.pvalues,
            "hc3_ci_low": hc3_low,
            "hc3_ci_high": hc3_high,
        }
    )


def _hypotheses(baseline: RegressionResultsWrapper) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the full OLS covariance for single and simultaneous restrictions."""
    contrasts = []
    for restriction in CONTRASTS:
        test = baseline.t_test(restriction)
        low, high = test.conf_int()[0]
        pvalue = np.asarray(test.pvalue).item()
        contrasts.append(
            {
                "contrast": restriction,
                "estimate": test.effect.item(),
                "std_err": test.sd.item(),
                "t": test.tvalue.item(),
                "pvalue": pvalue,
                "ci_low": low,
                "ci_high": high,
                "bonferroni_pvalue": min(1.0, len(CONTRASTS) * pvalue),
            }
        )

    tests = []
    for restriction in ("x4 = 0", ", ".join(CONTRASTS)):
        test = baseline.f_test(restriction)
        tests.append(
            {
                "restriction": restriction,
                "f": float(test.fvalue),
                "df_num": int(test.df_num),
                "df_denom": int(test.df_denom),
                "pvalue": float(test.pvalue),
            }
        )
    return pd.DataFrame(contrasts), pd.DataFrame(tests)


def _diagnostics(name: str, fit: RegressionResultsWrapper) -> tuple[dict, pd.DataFrame]:
    x = fit.model.exog
    vif = pd.DataFrame(
        {
            "model": name,
            "term": fit.model.exog_names[1:],
            "vif": [variance_inflation_factor(x, i) for i in range(1, x.shape[1])],
        }
    )
    ad, ad_p = normal_ad(fit.resid)
    bp, bp_p, _, _ = het_breuschpagan(fit.resid, x)
    jb, jb_p, _, _ = jarque_bera(fit.resid)
    row = {
        "model": name,
        "ad_stat": ad,
        "ad_pvalue": ad_p,
        "bp_lm": bp,
        "bp_pvalue": bp_p,
        "jb_stat": jb,
        "jb_pvalue": jb_p,
        "max_vif": vif.vif.max(),
    }
    # Trimming leaves gaps. Applying these tests to compressed time distorts lags.
    if name == "baseline_y":
        row["dw"] = durbin_watson(fit.resid)
        lb = acorr_ljungbox(fit.resid, lags=[10, 20], return_df=True)
        for lag in (10, 20):
            row[f"lb{lag}_stat"] = lb.loc[lag, "lb_stat"]
            row[f"lb{lag}_pvalue"] = lb.loc[lag, "lb_pvalue"]
    return row, vif


def _fit_summary(name: str, fit: RegressionResultsWrapper, n: int, shift: float) -> dict:
    """Score in-sample fits only on their own rows, in the original y units."""
    is_log = fit.model.endog_names == "y_log"
    fitted = fit.fittedvalues
    if is_log:
        fitted = np.exp(fitted) - shift  # Direct inverse, without smearing correction.
    error = fit.model.data.frame["y"] - fitted
    return {
        "model": name,
        "response": "log(y+shift)" if is_log else "y",
        "sample": "full" if fit.nobs == n else "retained",
        "n": int(fit.nobs),
        "adj_r2": fit.rsquared_adj,
        "aic": fit.aic,
        "bic": fit.bic,
        "rmse_y": np.sqrt(np.mean(error**2)),
        "mae_y": np.mean(np.abs(error)),
        "log_shift": shift if is_log else 0.0,
        "formula": fit.model.formula,
    }


def run_regression(df: pd.DataFrame, output_dir: Path) -> None:
    """Write regression tables for a complete, time-ordered frame with y and x1–x5.

    Compare AIC, BIC and adjusted R² only within one response and sample.
    Trimming is a sensitivity check. Nominal intervals do not adjust for selection.
    """
    validate(df)
    data = df.reset_index(drop=True)
    for x in ("x3", "x5"):
        data[f"{x}_c"] = data[x] - data[x].mean()
    minimum = data.y.min()
    shift = 1.0 - minimum if minimum <= 0 else 0.0
    data["y_log"] = np.log(data.y + shift)
    selection, steps, selected = _select_main_effects(data)

    def fit(formula, frame=data):
        return ols(formula, data=frame, missing="raise").fit()

    baseline = fit("y ~ " + " + ".join(FEATURES))
    log_full = fit("y_log ~ " + INTERACTION)
    base_flags = _influence("baseline_y", baseline)
    log_flags = _influence("log_full", log_full)
    # Preserve the full-sample centering and shift. Only the log fit defines this mask.
    retained = data.loc[~log_flags.flagged].copy()
    no_x4 = "x1 + x2 + x3_c + x5_c + x3_c:x5_c"
    models = {
        "baseline_y": baseline,
        "selected_main": fit("y ~ " + (" + ".join(selected) or "1")),
        "interaction_with_x4": fit("y ~ " + INTERACTION),
        "interaction_no_x4": fit("y ~ " + no_x4),
        "log_full": log_full,
        "log_trim": fit("y_log ~ " + INTERACTION, retained),
        "log_trim_no_x4": fit("y_log ~ " + no_x4, retained),
    }

    summaries, diagnostics, vifs, coefficients, anova = [], [], [], [], []
    for name, model in models.items():
        summaries.append(_fit_summary(name, model, len(data), shift))
        diagnostic, vif = _diagnostics(name, model)
        diagnostics.append(diagnostic)
        vifs.append(vif)
        coefficients.append(_coefficients(name, model))
        if name in ("baseline_y", "log_trim"):
            table = anova_lm(model, typ=2).rename_axis("term").reset_index()
            table.insert(0, "model", name)
            anova.append(table)

    contrasts, f_tests = _hypotheses(baseline)
    tables = {
        "models": pd.DataFrame(summaries),
        "diagnostics": pd.DataFrame(diagnostics),
        "influence": pd.concat([base_flags, log_flags]),
        "coefficients": pd.concat(coefficients),
        "contrasts": contrasts,
        "f_tests": f_tests,
        "vif": pd.concat(vifs),
        "anova": pd.concat(anova),
        "selection": selection,
        "selection_steps": steps,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
