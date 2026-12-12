"""Fit the approved Run 03 configuration on development data and verify reload."""

import json
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from assignment_4.run_experiment import (
    DEVELOPMENT_END, DEVELOPMENT_START, build_preprocessor, read_development, select_model_inputs,
)


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    workspace = Path(__file__).resolve().parent
    root = workspace.parent
    experiment = workspace / "experiments" / "03_logistic_log_areas"
    freeze_path = experiment.with_suffix(".freeze.json")
    config = json.loads(freeze_path.read_text(encoding="utf-8"))
    run = json.loads(experiment.with_suffix(".json").read_text(encoding="utf-8"))
    result = json.loads(experiment.with_suffix(".result.json").read_text(encoding="utf-8"))
    review = json.loads(experiment.with_suffix(".review.json").read_text(encoding="utf-8"))
    experiment_fits = sum(
        json.loads(path.read_text(encoding="utf-8"))["fits"]
        for path in experiment.parent.glob("0[0-4]_*.result.json")
    )
    for key in ("dataset", "features", "estimator", "preprocessing"):
        if config[key] != run[key]:
            raise ValueError(f"Frozen {key} differs from the approved run")
    if config["selected_run"] != run["run"] or config["model"] != result["best_hyperparameters"]:
        raise ValueError("Frozen model parameters differ from the approved result")
    if config["calibration"] != "none" or config["classification_threshold"] != 0.5:
        raise ValueError("Expected uncalibrated probabilities and a threshold of 0.50")
    if config["training_window"] != {
        "start_inclusive": DEVELOPMENT_START.isoformat(),
        "end_exclusive": DEVELOPMENT_END.isoformat(),
    }:
        raise ValueError("Frozen dates must match the development window")

    model_path = workspace / "artifacts" / f"{config['model_version']}.joblib"
    metadata_path = model_path.with_suffix(".metadata.json")
    if model_path.exists() or metadata_path.exists():
        raise FileExistsError("Frozen artifact already exists")

    data_path = root / config["dataset"]
    data = read_development(data_path)
    if len(data) != config["expected_training_rows"]:
        raise ValueError("Development row count differs from the approved freeze configuration")
    inputs = select_model_inputs(data)
    if list(inputs.columns) != config["features"]:
        raise ValueError("Training input order differs from the frozen feature order")
    transformer = build_preprocessor(config["features"], **config["preprocessing"])
    steps = {name: list(branch.named_steps) for name, branch, _ in transformer.transformers}
    if steps != config["preprocessing_steps"]:
        raise ValueError("Preprocessing steps differ from the frozen configuration")

    pipeline = Pipeline([("preprocess", transformer), ("model", LogisticRegression(**config["model"]))])
    started = perf_counter()
    pipeline.fit(inputs, data["target"].to_numpy(dtype=int))
    fit_seconds = perf_counter() - started
    probabilities = pipeline.predict_proba(inputs)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    restored = joblib.load(model_path)
    restored_probabilities = restored.predict_proba(inputs)
    class_one = pipeline.classes_.tolist().index(1)
    threshold = config["classification_threshold"]
    same_probabilities = np.array_equal(probabilities, restored_probabilities)
    same_classes = np.array_equal(pipeline.classes_, restored.classes_) and np.array_equal(
        probabilities[:, class_one] >= threshold, restored_probabilities[:, class_one] >= threshold,
    )
    if not (same_probabilities and same_classes):
        raise ValueError("Reloaded predictions differ from the fitted pipeline")

    metadata = {
        **config,
        "freeze_config": freeze_path.relative_to(root).as_posix(),
        "freeze_config_sha256": _sha256(freeze_path),
        "model_artifact": model_path.relative_to(root).as_posix(),
        "model_sha256": _sha256(model_path),
        "development_csv_sha256": _sha256(data_path),
        "observed_training_date_range": [data["sale_date"].min().date().isoformat(),
                                         data["sale_date"].max().date().isoformat()],
        "training_rows": len(data),
        "fit_counts": {"benchmark_and_search": experiment_fits, "development_review": review["additional_fits"],
                       "final_training": 1},
        "fit_seconds": fit_seconds,
        "dependency_versions": {
            "python": python_version(),
            **{name: version(name) for name in ("scikit-learn", "scipy", "numpy", "pandas", "joblib", "openpyxl")},
        },
        "reload_verification": {"rows": len(inputs), "exact_probabilities": True, "exact_classes": True},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {model_path.relative_to(root).as_posix()} and {metadata_path.relative_to(root).as_posix()}")
    print(f"One fit on {len(data):,} rows in {fit_seconds:.3f} s. Reload predictions match exactly.")


if __name__ == "__main__":
    main()
