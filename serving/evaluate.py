"""Reproduce the held-out evaluation of the selected forecasting model."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error

from modeling import MODEL_FEATURES, build_model_table, make_hour_model


def load_hourly_data(file_path):
    """Read the hourly CSV and restore timezone-aware timestamps."""
    hourly = pd.read_csv(file_path)

    for column in ["hour_start", "hour_end"]:
        hourly[column] = (
            pd.to_datetime(hourly[column], utc=True)
            .dt.tz_convert("Europe/Rome")
        )

    return hourly


def fit_evaluation_model(input_path):
    """Fit the selected pipeline and return it with the original holdout."""
    hourly = load_hourly_data(input_path)

    # Stop if the source table is incomplete.
    expected_times = pd.date_range(
        "2013-11-01",
        "2013-12-01",
        freq="1h",
        inclusive="left",
        tz="Europe/Rome",
    )

    observed_times = pd.DatetimeIndex(
        hourly["hour_start"].sort_values()
    )

    if not observed_times.equals(expected_times):
        raise ValueError("Unexpected hourly timestamp coverage.")

    if not hourly["valid_intervals"].eq(6).all():
        raise ValueError("Incomplete hourly observations found.")

    model_table = build_model_table(hourly)

    test_start = pd.Timestamp("2013-11-22", tz="Europe/Rome")

    # Filter training rows with insufficient historical context.
    train_data = (
        model_table.loc[model_table["hour_start"] < test_start]
        .dropna(subset=["internet_activity"] + MODEL_FEATURES)
        .copy()
    )

    test_data = model_table.loc[
        model_table["hour_start"] >= test_start
    ].copy()

    if len(train_data) != 480 or len(test_data) != 216:
        raise ValueError("Unexpected training or test row count.")

    if test_data[
        ["internet_activity"] + MODEL_FEATURES
    ].isna().any().any():
        raise ValueError("Missing test target or predictors.")

    # Refit the previously selected model on development data only.
    model = make_hour_model()
    model.fit(
        train_data[MODEL_FEATURES],
        train_data["internet_activity"],
    )

    return model, train_data, test_data


def main():
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "data" / "processed" / "region_1_2013-11_hourly.csv"
    output_dir = project_dir / "outputs" / "reproduced"
    output_dir.mkdir(parents=True, exist_ok=True)
    model, train_data, test_data = fit_evaluation_model(input_path)

    predictions = test_data[
        ["hour_start", "hour_end", "internet_activity"]
    ].copy()

    predictions["prediction_persistence"] = test_data["lag_1"]
    predictions["prediction_daily"] = test_data["lag_24"]
    predictions["prediction_final"] = model.predict(
        test_data[MODEL_FEATURES]
    )

    prediction_columns = {
        "Persistence": "prediction_persistence",
        "Daily seasonal": "prediction_daily",
        "Linear regression + hour": "prediction_final",
    }

    metrics = pd.DataFrame([
        {
            "model": model_name,
            "mae": mean_absolute_error(
                predictions["internet_activity"],
                predictions[column],
            ),
            "evaluated_hours": len(predictions),
        }
        for model_name, column in prediction_columns.items()
    ])

    predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    metrics.to_csv(
        output_dir / "test_metrics.csv",
        index=False,
    )

    print("Training rows:", len(train_data))
    print("Test rows:", len(test_data))
    print("\nHeld-out test results:")
    print(metrics.sort_values("mae").to_string(index=False))
    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
