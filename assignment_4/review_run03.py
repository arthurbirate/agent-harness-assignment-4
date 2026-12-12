"""Check Run 03 on chronological out-of-fold development predictions."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    brier_score_loss, confusion_matrix, log_loss, precision_score, recall_score, roc_auc_score,
)

from assignment_4.run_experiment import (
    build_logistic_search, expanding_folds, read_development, select_model_inputs,
)


def calibration_bins(predictions):
    edges = np.linspace(0, 1, 11)
    indices = pd.cut(predictions["probability"], edges, include_lowest=True, labels=False)
    bins = predictions.groupby(indices).agg(
        count=("target", "size"), mean_probability=("probability", "mean"), observed_share=("target", "mean"),
    ).reindex(range(10))
    bins["count"] = bins["count"].fillna(0).astype(int)
    records = bins.astype(object).where(bins.notna(), None).to_dict("records")
    return [
        {"lower": round(float(edges[index]), 1), "upper": round(float(edges[index + 1]), 1), **row}
        for index, row in enumerate(records)
    ]


def save_calibration_plot(calibration, path, title):
    bins = pd.DataFrame(calibration)
    edges = np.linspace(0, 1, 11)
    figure, (curve, counts) = plt.subplots(2, 1, figsize=(7.5, 7), layout="constrained")
    curve.plot([0, 1], [0, 1], "--", color="0.45", label="Perfect calibration")
    curve.plot(bins["mean_probability"], bins["observed_share"], "o-", color="#145b83", label="Run 03")
    curve.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
              ylabel="Observed class 1 share", title=title)
    curve.legend(loc="upper left")
    bars = counts.bar(edges[:-1] + 0.05, bins["count"], width=0.085, color="#145b83")
    counts.bar_label(bars, padding=3)
    counts.set(xlim=(0, 1), ylim=(0, bins["count"].max() * 1.18), xticks=edges,
               xlabel="Predicted probability bin", ylabel="Sales per bin")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    started = perf_counter()
    experiments = Path(__file__).resolve().with_name("experiments")
    config = json.loads((experiments / "03_logistic_log_areas.json").read_text(encoding="utf-8"))
    result = json.loads((experiments / "03_logistic_log_areas.result.json").read_text(encoding="utf-8"))
    data_path = experiments.parents[1] / config["dataset"]
    data = read_development(data_path)
    targets = data["target"].to_numpy(dtype=int)
    inputs = select_model_inputs(data)
    if list(inputs.columns) != config["features"]:
        raise ValueError("Review features differ from the Run 03 configuration")
    folds = expanding_folds(data["sale_date"], data["target"])
    template = build_logistic_search(config, folds).estimator
    predictions = []
    for (train, validation), saved in zip(folds, result["folds"], strict=True):
        pipeline = clone(template).set_params(model__C=result["best_hyperparameters"]["C"])
        pipeline.fit(inputs.iloc[train], targets[train])
        class_one = pipeline.classes_.tolist().index(1)
        probabilities = pipeline.predict_proba(inputs.iloc[validation])[:, class_one]
        if not np.isclose(brier_score_loss(targets[validation], probabilities), saved["brier_loss"], atol=1e-12, rtol=0):
            raise ValueError(f"Did not reproduce the saved Brier loss for {saved['validation_month']}")
        month = data.iloc[validation][["sale_date", "target"]].copy()
        month["probability"] = probabilities
        predictions.append(month)

    oof = pd.concat(predictions).sort_values("sale_date", kind="stable")
    expected_rows = data.index[data["sale_date"].dt.month.ge(3)]
    if not oof.index.is_unique or not oof.index.sort_values().equals(expected_rows):
        raise ValueError("Every March–June sale must have exactly one out-of-fold prediction")
    truth = oof["target"].to_numpy(dtype=int)
    probability = oof["probability"].to_numpy()
    predicted = probability >= 0.5
    calibration = calibration_bins(oof)
    metrics = {
        "additional_fits": len(folds),
        "validation_rows": len(oof),
        "threshold": 0.5,
        "mean_monthly_brier_loss": result["mean_brier_loss"],
        "pooled_brier_loss": brier_score_loss(truth, probability),
        "roc_auc": roc_auc_score(truth, probability),
        "log_loss": log_loss(truth, probability),
        "precision": precision_score(truth, predicted),
        "recall": recall_score(truth, predicted),
        "confusion_matrix_actual_rows_predicted_columns_0_1": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        "mean_predicted_probability": float(probability.mean()),
        "observed_class_1_share": float(truth.mean()),
        "calibration_bins": calibration,
    }
    save_calibration_plot(calibration, experiments / "03_logistic_log_areas.calibration.png",
                          "Run 03 calibration · March–June 2025")
    oof.to_csv(data_path.with_name("run03_oof.csv"), index=False)
    metrics["elapsed_seconds"] = perf_counter() - started
    (experiments / "03_logistic_log_areas.review.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
