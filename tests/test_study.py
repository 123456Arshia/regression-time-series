"""Guard the archived evidence, sensitivity calculations and data assumptions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regression_ts.data import DATA_FILE, load_data, score_archive, validate
from regression_ts.sensitivity import block_scores, conditional_slopes, expanding_predictions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def test_archive_scores_and_published_evidence():
    archive = score_archive(load_data(DATA), DATA)
    pd.testing.assert_frame_equal(archive, pd.read_csv(ROOT / "results/original_scores.csv"))
    scores = archive.set_index("model")
    assert scores.loc[["arima", "ols", "sarimax"], "rmse"].round(2).tolist() == [2.22, 1.57, 1.54]
    fresh = pd.read_csv(ROOT / "results/forecast/predictions.csv")
    np.testing.assert_allclose(fresh.y, load_data(DATA).y.iloc[208:])
    published = pd.read_csv(ROOT / "results/forecast/metrics.csv")
    for row in published.itertuples():
        assert np.sqrt(((fresh[row.model] - fresh.y) ** 2).mean()) == pytest.approx(row.rmse)


def test_reject_changed_inputs(tmp_path):
    raw = load_data(DATA)
    bad = raw.copy()
    bad.loc[15, "x1"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        validate(bad)
    with pytest.raises(ValueError, match="indices"):
        validate(raw.iloc[::-1])
    with pytest.raises(ValueError, match="predictors"):
        validate(raw.drop(columns="x1"))
    (tmp_path / DATA_FILE).write_text("wrong file")
    with pytest.raises(ValueError, match="checksum"):
        load_data(tmp_path)
    rows = pd.read_csv(DATA / "original_predictions.csv")
    rows.iloc[::-1].to_csv(tmp_path / "original_predictions.csv", index=False)
    with pytest.raises(ValueError, match="targets"):
        score_archive(raw, tmp_path)


def test_slopes_match_slope_in_centered_parameterization():
    df = load_data(DATA)
    table = conditional_slopes(df)
    coef = pd.read_csv(ROOT / "results/regression/coefficients.csv")
    params = coef[coef.model == "interaction_with_x4"].set_index("term").estimate
    slope = params["x3_c"] + params["x3_c:x5_c"] * (table.x5 - df.x5.mean())
    np.testing.assert_allclose(table.slope, slope)
    assert (table.ci_low < table.slope).all() and (table.slope < table.ci_high).all()
    assert table.iloc[0].ci_high < 0 < table.iloc[-1].ci_low


def test_expanding_blocks_are_disjoint_and_use_only_past_targets():
    df = load_data(DATA)
    pred = expanding_predictions(df)
    np.testing.assert_array_equal(pred.time, np.arange(156, 260))
    np.testing.assert_array_equal(pred.train_end + pred.horizon, pred.time)
    for end, block in pred.groupby("train_end"):
        assert len(block) == 26
        changed = df.copy()
        changed.loc[changed.time > end, "y"] += 500
        other = expanding_predictions(changed).loc[block.index]
        pd.testing.assert_frame_equal(block.drop(columns="y"), other.drop(columns="y"))
    scores = block_scores(pred)
    pd.testing.assert_frame_equal(
        scores.astype({"train_end": str}),
        pd.read_csv(ROOT / "results/sensitivity/scores.csv", dtype={"train_end": str}),
    )
    pooled = scores[scores.train_end == "pooled"].set_index("model")
    assert pooled.loc["interaction", "rmse"] == pytest.approx(2.18710799)
    for model in pooled.index:
        assert pooled.loc[model, "rmse"] == pytest.approx(
            np.linalg.norm(pred[model] - pred.y) / np.sqrt(104)
        )
