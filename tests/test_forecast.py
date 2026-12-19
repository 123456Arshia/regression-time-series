"""Independent score calculations and information-boundary tests for the holdout."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regression_ts.forecast import run_forecast

DATA = Path(__file__).resolve().parents[1] / "data" / "project_regression_diagnostics_data.csv"


@pytest.fixture(scope="module")
def forecast(tmp_path_factory):
    source = pd.read_csv(DATA)
    before = source.copy()
    root = tmp_path_factory.mktemp("forecast")
    run_forecast(source, root)
    pd.testing.assert_frame_equal(source, before)
    return {p.stem: pd.read_csv(p) for p in root.glob("*.csv")}


def test_holdout_and_baselines(forecast):
    source = pd.read_csv(DATA)
    pred = forecast["predictions"]
    np.testing.assert_array_equal(pred.time, np.arange(208, 260))
    np.testing.assert_allclose(pred.y, source.y.iloc[208:])
    np.testing.assert_allclose(pred["mean"], source.y.iloc[:208].mean())
    np.testing.assert_allclose(pred["last"], source.y.iloc[207])
    np.testing.assert_allclose(pred.naive_rolling, source.y.iloc[207:-1])

    # Recover both OLS predictions using an independent least-squares solve.
    x = np.column_stack([np.ones(len(source)), source.loc[:, "x1":"x5"]])
    interaction = np.column_stack([x, source.x3 * source.x5])
    for key, design in (("ols", x), ("ols_interaction", interaction)):
        coef, *_ = np.linalg.lstsq(design[:208], source.y.iloc[:208], rcond=None)
        np.testing.assert_allclose(pred[key], design[208:] @ coef, atol=1e-10)


def test_training_selection(forecast):
    stationarity = forecast["stationarity"].iloc[0]
    assert stationarity.n_train == 208 and stationarity.adf_pvalue < 0.05
    grid = forecast["grid"]
    metrics = forecast["metrics"].set_index("model")
    for family in ("arima", "sarimax"):
        rows = grid.loc[grid.family == family]
        assert (rows.d == 0).all()
        assert set(zip(rows.p, rows.q)) == {(p, q) for p in range(4) for q in range(4)}
        assert rows.selected.sum() == rows.selected_converged.sum() == 1
        original = rows.loc[rows.selected].iloc[0]
        restricted = rows.loc[rows.selected_converged].iloc[0]
        assert original.aic == rows.aic.min() == metrics.loc[family, "aic"]
        assert restricted.converged and restricted.aic == rows.loc[rows.converged, "aic"].min()
        assert restricted.aic == metrics.loc[f"{family}_converged", "aic"]
        assert original.converged == metrics.loc[family, "converged"]
    assert metrics.loc["sarimax", "order"] == metrics.loc["sarimax_refit", "order"]


def test_scores_and_intervals(forecast):
    metrics = forecast["metrics"].set_index("model")
    pred = forecast["predictions"]
    for key, row in metrics.iterrows():
        error = (pred[key] - pred.y).to_numpy()
        assert row.rmse == pytest.approx(np.linalg.norm(error) / np.sqrt(52))
        assert row.mae == pytest.approx(np.linalg.norm(error, ord=1) / 52)
        assert row.bias == pytest.approx(error.mean())
        if key.startswith(("arima", "sarimax")):
            lo, hi = pred[f"{key}_lower"], pred[f"{key}_upper"]
            assert pred[key].between(lo, hi).all()
            assert pred.y.between(lo, hi).mean() == pytest.approx(row.coverage_95)
            assert (hi - lo).mean() == pytest.approx(row.mean_width_95)

    assert metrics.loc["ols", "rmse"] == pytest.approx(1.57430846)
    assert metrics.loc["ols_interaction", "rmse"] == pytest.approx(1.28275092)
    assert metrics.loc["ols_interaction", "mae"] == pytest.approx(1.10381479)
    # Allow small solver-dependent differences in the unconstrained fits.
    assert metrics.loc["arima", "rmse"] == pytest.approx(2.21954, abs=0.01)
    assert metrics.loc["sarimax", "rmse"] == pytest.approx(1.54425, abs=0.01)


def test_fixed_predictions_ignore_held_out_outcomes(forecast, tmp_path):
    changed = pd.read_csv(DATA)
    changed.loc[208:, "y"] += 100
    run_forecast(changed, tmp_path)
    alternate = pd.read_csv(tmp_path / "predictions.csv")
    original = forecast["predictions"]
    fixed = original.columns.difference(["y", "naive_rolling"])
    np.testing.assert_allclose(alternate[fixed], original[fixed])
    np.testing.assert_allclose(alternate.naive_rolling - original.naive_rolling, [0] + [100] * 51)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "grid.csv"), forecast["grid"])


def test_rejects_reversed_order(tmp_path):
    with pytest.raises(ValueError, match="increasing time"):
        run_forecast(pd.read_csv(DATA).iloc[::-1], tmp_path)
