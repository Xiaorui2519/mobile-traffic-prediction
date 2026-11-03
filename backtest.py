"""Reproduce expanding-window validation on development data."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

from evaluate import load_hourly_data
from modeling import (
    HISTORY_FEATURES,
    MODEL_FEATURES,
    build_model_table,
    make_hour_model,
)


def main():
    project_dir = Path(__file__).resolve().parent

    input_path = (
        project_dir / "data" / "processed"
        / "region_1_2013-11_hourly.csv"
    )

    output_dir = project_dir / "outputs" / "reproduced"
    output_dir.mkdir(parents=True, exist_ok=True)

    hourly = load_hourly_data(input_path)

    # Restrict model development to dates before the final test.
    development_end = pd.Timestamp(
        "2013-11-22", tz="Europe/Rome"
    )

    development = hourly.loc[
        hourly["hour_start"] < development_end
    ].copy()

    model_data = (
        build_model_table(development)
        .dropna(subset=["internet_activity"] + MODEL_FEATURES)
        .reset_index(drop=True)
    )

    folds = [
        (1, "2013-11-08", "2013-11-15", 144),
        (2, "2013-11-15", "2013-11-22", 312),
    ]

    metric_rows = []

    for fold, start_text, end_text, expected_train_rows in folds:
        start = pd.Timestamp(start_text, tz="Europe/Rome")
        end = pd.Timestamp(end_text, tz="Europe/Rome")

        train = model_data.loc[
            model_data["hour_start"] < start
        ].copy()

        validation = model_data.loc[
            (model_data["hour_start"] >= start)
            & (model_data["hour_start"] < end)
        ].copy()

        if len(train) != expected_train_rows or len(validation) != 168:
            raise ValueError(f"Unexpected row counts in Fold {fold}.")

        predictions = validation[
            ["hour_start", "internet_activity"]
        ].copy()

        predictions["Persistence"] = validation["lag_1"]
        predictions["Daily seasonal"] = validation["lag_24"]

        # Create independent models for each fold.
        candidates = {
            "Linear regression": (
                LinearRegression(),
                HISTORY_FEATURES,
            ),
            "Linear regression + hour": (
                make_hour_model(),
                MODEL_FEATURES,
            ),
            "Decision tree": (
                DecisionTreeRegressor(
                    max_depth=3,
                    min_samples_leaf=8,
                    random_state=42,
                ),
                MODEL_FEATURES,
            ),
        }

        for name, (model, features) in candidates.items():
            model.fit(
                train[features],
                train["internet_activity"],
            )

            predictions[name] = model.predict(
                validation[features]
            )

        for name in ["Persistence", "Daily seasonal"] + list(candidates):
            metric_rows.append({
                "fold": fold,
                "model": name,
                "mae": mean_absolute_error(
                    predictions["internet_activity"],
                    predictions[name],
                ),
                "evaluated_hours": len(validation),
            })

        predictions.to_csv(
            output_dir / f"fold_{fold}_predictions.csv",
            index=False,
        )

    metrics = pd.DataFrame(metric_rows)

    summary = metrics.pivot(
        index="model",
        columns="fold",
        values="mae",
    ).rename(columns={
        1: "fold_1_mae",
        2: "fold_2_mae",
    })

    # Both validation folds contain 168 hours.
    summary["combined_mae"] = summary[
        ["fold_1_mae", "fold_2_mae"]
    ].mean(axis=1)

    summary = summary.sort_values("combined_mae")

    metrics.to_csv(
        output_dir / "backtest_metrics.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "backtest_summary.csv",
        index=True,
    )

    print(summary.to_string())
    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()