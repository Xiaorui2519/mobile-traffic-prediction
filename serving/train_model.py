"""Reproduce the project's holdout MAE and export the fitted pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from numpy.testing import assert_array_equal
from sklearn.metrics import mean_absolute_error

from evaluate import fit_evaluation_model
from modeling import MODEL_FEATURES

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "traffic_model.joblib"


def main():
    input_path = PROJECT_DIR / "data" / "processed" / "region_1_2013-11_hourly.csv"
    model, train_data, test_data = fit_evaluation_model(input_path)
    test_features = test_data[MODEL_FEATURES]
    predictions = model.predict(test_features)
    mae = mean_absolute_error(test_data["internet_activity"], predictions)
    print(f"Held-out MAE: {mae:.3f} ({len(train_data)} train, {len(test_data)} test hours)")
    if f"{mae:.3f}" != "5.046":
        raise ValueError(f"Expected a held-out MAE of 5.046 (rounded), got {mae:.6f}.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as temp_dir:
        candidate = Path(temp_dir) / MODEL_PATH.name
        joblib.dump(model, candidate)
        assert_array_equal(joblib.load(candidate).predict(test_features), predictions)
        candidate.replace(MODEL_PATH)
    print("Saved and verified:", MODEL_PATH)


if __name__ == "__main__":
    main()
