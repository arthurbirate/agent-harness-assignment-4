"""Score the verified holdout once with the frozen pipeline."""

import argparse
import json
from importlib.metadata import version
from platform import python_version
from statistics import mean

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, log_loss, precision_score, recall_score, roc_auc_score,
)

from assignment_4.build_final_dataset import FULL_YEAR_CSV, ROOT, VERIFICATION, YEAR_END, verify_frozen_files
from assignment_4.freeze_model import _sha256
from assignment_4.review_run03 import calibration_bins, save_calibration_plot
from assignment_4.run_experiment import DEVELOPMENT_END, FEATURE_DTYPES, read_development


PREDICTIONS = FULL_YEAR_CSV.with_name("run03_holdout_predictions.csv")
RESULTS = ROOT / "assignment_4/experiments/03_logistic_log_areas.holdout.json"
PLOT = RESULTS.with_suffix(".calibration.png")
COMMAND = "uv run --locked --with matplotlib python -B -m assignment_4.evaluate_holdout"


def metrics(truth, probability, threshold):
    prediction = probability >= threshold
    return {
        "brier_loss": brier_score_loss(truth, probability), "roc_auc": roc_auc_score(truth, probability),
        "log_loss": log_loss(truth, probability), "accuracy": accuracy_score(truth, prediction),
        "precision": precision_score(truth, prediction, zero_division=0),
        "recall": recall_score(truth, prediction, zero_division=0),
        "confusion_matrix_actual_rows_predicted_columns_0_1":
            confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Regenerate metrics from saved predictions")
    report_only = parser.parse_args().report_only
    metadata = verify_frozen_files()
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    for key in ("freeze_config_sha256", "model_sha256", "development_csv_sha256"):
        if verification[key] != metadata[key]:
            raise ValueError(f"Dataset verification refers to a different frozen artifact: {key}")
    if (verification["expected"] != verification["actual"] or not verification["development_byte_identical"]
            or _sha256(FULL_YEAR_CSV) != verification["full_year_csv_sha256"]):
        raise ValueError("Full-year dataset has not passed verification")

    threshold = metadata["classification_threshold"]
    if report_only:
        saved = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else None
        if saved and _sha256(PREDICTIONS) != saved["predictions_sha256"]:
            raise ValueError("Saved predictions hash mismatch")
        predictions = pd.read_csv(PREDICTIONS, parse_dates=["sale_date"], converters={"probability": float})
    else:
        if RESULTS.exists() or PREDICTIONS.exists():
            raise FileExistsError("Holdout predictions already exist. Use --report-only to regenerate reports.")
        for name, expected in metadata["dependency_versions"].items():
            installed = python_version() if name == "python" else version(name)
            if installed != expected:
                raise ValueError(f"Frozen dependency version mismatch: {name}")
        year = pd.read_csv(FULL_YEAR_CSV, dtype=FEATURE_DTYPES, parse_dates=["sale_date"])
        dates = year["sale_date"]
        holdout = year.loc[dates.between(pd.Timestamp(DEVELOPMENT_END), pd.Timestamp(YEAR_END), inclusive="left")]
        if len(holdout) != verification["actual"]["holdout_rows"]:
            raise ValueError("Unexpected holdout row count")
        pipeline = joblib.load(ROOT / metadata["model_artifact"])
        inputs = holdout.loc[:, metadata["features"]]
        if pipeline.feature_names_in_.tolist() != inputs.columns.tolist():
            raise ValueError("Holdout input order differs from the frozen pipeline")
        predictions = holdout[["sale_date", "target"]].copy()
        class_one = pipeline.classes_.tolist().index(1)
        predictions["probability"] = pipeline.predict_proba(inputs)[:, class_one]
        predictions["predicted_class"] = predictions["probability"].ge(threshold).astype(int)
        predictions.sort_values("sale_date", kind="stable").to_csv(PREDICTIONS, index=False, mode="x")

    development = read_development()
    prior = float(development["target"].mean())
    truth = predictions["target"].to_numpy(dtype=int)
    probability = predictions["probability"].to_numpy()
    months = []
    for month, rows in predictions.groupby(predictions["sale_date"].dt.strftime("%Y-%m")):
        months.append({
            "month": month, "rows": len(rows), "brier_loss": brier_score_loss(rows["target"], rows["probability"]),
            "benchmark_brier_loss": brier_score_loss(rows["target"], np.full(len(rows), prior)),
        })
    calibration = calibration_bins(predictions)
    save_calibration_plot(calibration, PLOT, "Run 03 holdout calibration · July–December 2025")
    report = {
        "model_version": metadata["model_version"], "model_sha256": metadata["model_sha256"],
        "freeze_config_sha256": metadata["freeze_config_sha256"], "threshold": threshold,
        "dataset_verification": verification, "rows": len(predictions), "model_fits": 0,
        "date_range": [predictions["sale_date"].min().date().isoformat(), predictions["sale_date"].max().date().isoformat()],
        "model": metrics(truth, probability, threshold), "monthly": months,
        "mean_monthly_brier_loss": mean(month["brier_loss"] for month in months),
        "benchmark": {"constant_probability": prior, **metrics(truth, np.full(len(truth), prior), threshold)},
        "mean_predicted_probability": float(probability.mean()), "observed_class_1_share": float(truth.mean()),
        "calibration_bins": calibration,
        "predictions": PREDICTIONS.relative_to(ROOT).as_posix(), "predictions_sha256": _sha256(PREDICTIONS),
        "calibration_plot": PLOT.relative_to(ROOT).as_posix(),
        "scoring_command": COMMAND, "rerun_command": f"{COMMAND} --report-only",
    }
    RESULTS.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
