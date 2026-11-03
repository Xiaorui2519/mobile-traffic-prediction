"""Feature preparation and model construction for hourly forecasting."""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


HISTORY_FEATURES = ["lag_1", "lag_2", "lag_24"]
MODEL_FEATURES = HISTORY_FEATURES + ["hour"]


def build_model_table(hourly_data):
    """Create historical predictors from a continuous hourly table."""
    table = (
        hourly_data
        .sort_values("hour_start")
        .reset_index(drop=True)
        .copy()
    )

    if table["hour_start"].duplicated().any():
        raise ValueError("Duplicate hourly timestamps found.")

    time_steps = table["hour_start"].diff().dropna()

    if not time_steps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly timestamps must be continuous.")

    for lag in [1, 2, 24]:
        table[f"lag_{lag}"] = (
            table["internet_activity"].shift(lag)
        )

    table["hour"] = table["hour_start"].dt.hour

    return table


def make_hour_model():
    """Create a linear regression pipeline with hour indicators."""
    preprocessing = ColumnTransformer(
        transformers=[
            ("history", "passthrough", HISTORY_FEATURES),
            (
                "hour",
                OneHotEncoder(
                    categories=[list(range(24))],
                    drop="first",
                    sparse_output=False,
                ),
                ["hour"],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regression", LinearRegression()),
        ]
    )