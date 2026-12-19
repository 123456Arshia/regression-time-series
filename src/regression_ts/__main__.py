"""Run the full analysis or just recalculate the archived scores."""

import argparse
from pathlib import Path

from .data import load_data, score_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path, help="Input directory")
    parser.add_argument("--out", default=Path("build/results"), type=Path, help="Results directory")
    parser.add_argument(
        "--archive-only", action="store_true", help="Print original scores and exit"
    )
    args = parser.parse_args()

    frame = load_data(args.data)
    original = score_archive(frame, args.data)
    print("Original predictions, t = 208–259")
    print(original.round(6).to_string(index=False))
    if args.archive_only:
        return

    import pandas as pd

    from .figures import draw_figures
    from .forecast import run_forecast
    from .regression import run_regression
    from .sensitivity import run_sensitivity

    args.out.mkdir(parents=True, exist_ok=True)
    original.to_csv(args.out / "original_scores.csv", index=False)
    run_regression(frame, args.out / "regression")
    run_forecast(frame, args.out / "forecast")
    run_sensitivity(frame, args.out / "sensitivity")
    draw_figures(args.data, args.out)
    print("\nFresh fits, t = 208–259")
    rows = pd.read_csv(args.out / "forecast/metrics.csv")
    print(
        rows[["model", "protocol", "order", "converged", "rmse", "mae"]]
        .fillna("—")
        .round(6)
        .to_string(index=False)
    )
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
