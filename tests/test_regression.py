"""Reference results and independent numerical checks on the explanatory study."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regression_ts.regression import run_regression

DATA = Path(__file__).resolve().parents[1] / "data" / "project_regression_diagnostics_data.csv"


@pytest.fixture(scope="module")
def regression(tmp_path_factory):
    frame = pd.read_csv(DATA)
    before = frame.copy()
    root = tmp_path_factory.mktemp("regression")
    run_regression(frame, root)
    pd.testing.assert_frame_equal(frame, before)
    return {p.stem: pd.read_csv(p) for p in root.glob("*.csv")}


def test_full_sample_models_and_diagnostics(regression):
    fits = regression["models"].set_index("model")
    original = fits.loc[fits.response == "y"]
    assert (original.n == 260).all() and (original["sample"] == "full").all()
    assert original.loc["baseline_y", "adj_r2"] == pytest.approx(0.3353568253)
    assert original.loc["interaction_with_x4", "adj_r2"] == pytest.approx(0.4653692562)
    assert original.loc["interaction_no_x4", "aic"] == pytest.approx(1094.509183)
    diag = regression["diagnostics"].set_index("model")
    assert diag.loc["baseline_y", "max_vif"] == pytest.approx(7.3491016)
    assert diag.loc["baseline_y", "lb10_pvalue"] == pytest.approx(0.1451012955)
    assert diag.loc["log_trim", "ad_pvalue"] == pytest.approx(0.0181093063)


def test_selection_paths(regression):
    selection = regression["selection"]
    assert set(selection.method) == {"forward", "backward", "stepwise"}
    for row in selection.itertuples():
        assert set(row.selected_predictors.split(", ")) == {"x1", "x2", "x3", "x5"}
        path = regression["selection_steps"]
        scores = path.loc[path.method == row.method, "aic"]
        assert (np.diff(scores) < -1e-6).all()
        assert scores.iloc[-1] == pytest.approx(row.aic)
        assert row.aic == pytest.approx(1149.991632)


def test_contrasts_and_partial_f(regression):
    contrasts = regression["contrasts"].set_index("contrast")
    assert contrasts.loc["x1 - x2 = 0", "estimate"] == pytest.approx(3.10232842)
    assert (contrasts.bonferroni_pvalue < 0.05).all()
    tests = regression["f_tests"].set_index("df_num")
    assert tests.loc[3, "f"] == pytest.approx(39.66193932)
    assert tests.loc[3, "df_denom"] == 254
    anova = regression["anova"].set_index(["model", "term"])
    assert tests.loc[1, "f"] == pytest.approx(anova.loc[("baseline_y", "x4"), "F"])


def test_log_trim_influence_and_hc3(regression):
    influence = regression["influence"]
    for name, p, n_flags in [("baseline_y", 6, 14), ("log_full", 7, 17)]:
        rows = influence.loc[influence.model == name]
        expected = (
            (rows.student_resid.abs() > 3)
            | (rows.hat_diag > 2 * p / 260)
            | (rows.cooks_d > 4 / 260)
        )
        assert (expected == rows.flagged).all()
        assert rows.flagged.sum() == n_flags

    # Independently reconstruct the retained fit and HC3 sandwich in matrix form.
    raw = pd.read_csv(DATA)
    log = influence.loc[influence.model == "log_full"]
    keep = raw.time.isin(log.loc[~log.flagged, "time"])
    model = regression["models"].set_index("model").loc["log_trim"]
    assert model.n == keep.sum() == 243
    assert model["sample"] == "retained" and model.response == "log(y+shift)"
    shift = 1 - raw.y.min()
    assert model.log_shift == pytest.approx(shift)
    x3, x5 = raw.x3 - raw.x3.mean(), raw.x5 - raw.x5.mean()
    x = np.column_stack([np.ones(len(raw)), raw.x1, raw.x2, x3, raw.x4, x5, x3 * x5])[keep]
    z = np.log(raw.loc[keep, "y"].to_numpy() + shift)
    x_plus = np.linalg.pinv(x)
    beta = x_plus @ z
    residuals = z - x @ beta
    leverage = (x * x_plus.T).sum(axis=1)
    hc3_se = np.linalg.norm(x_plus * (residuals / (1 - leverage)), axis=1)
    coefs = regression["coefficients"]
    trimmed = coefs.loc[coefs.model == "log_trim"]
    np.testing.assert_allclose(trimmed.estimate, beta)
    np.testing.assert_allclose(trimmed.hc3_std_err, hc3_se)
    error_y = raw.loc[keep, "y"] - (np.exp(x @ beta) - shift)
    assert model.rmse_y == pytest.approx(np.sqrt(np.mean(error_y**2)))
