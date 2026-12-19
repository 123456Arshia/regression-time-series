"""Execute the two project notebooks independently, preserving clean source files."""

from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "build/notebooks"


def check_reference_values():
    """Keep the two tutorials consistent with the published study tables."""
    ols = pd.read_csv(DEST / "regression/model_comparison_full.csv").set_index("model")
    models = pd.read_csv(ROOT / "results/regression/models.csv").set_index("model")
    np.testing.assert_allclose(ols.adj_r2, models.loc[ols.index, "adj_r2"])
    metrics = pd.read_csv(DEST / "forecasting/18_model_comparison_table.csv")
    forecasts = pd.read_csv(ROOT / "results/forecast/metrics.csv").set_index("model")
    names = metrics.Model.str.split("(", regex=False).str[0].str.lower()
    np.testing.assert_allclose(
        metrics[["RMSE", "MAE"]].to_numpy(),
        forecasts.loc[names, ["rmse", "mae"]].to_numpy(),
        atol=0.01,
    )
    print("Notebook fits and forecast scores agree with the reference tables.")


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    for filename in ("01_regression.ipynb", "02_forecasting.ipynb"):
        path = ROOT / "notebooks" / filename
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        print(f"Running {filename}", flush=True)
        client = NotebookClient(
            book,
            timeout=180,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        )
        client.execute()
        nbformat.write(book, DEST / filename)
        print(f"Saved {DEST / filename}", flush=True)

    check_reference_values()


if __name__ == "__main__":
    main()
