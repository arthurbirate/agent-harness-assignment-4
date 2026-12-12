"""Run development experiments on chronological folds."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from assignment_4.build_dataset import DEVELOPMENT_CSV, DEVELOPMENT_END, DEVELOPMENT_START
from assignment_4.features import FEATURE_NAMES


CATEGORICAL = ("building_type", "zip_code")
AREA_FEATURES = ("building_floor_area", "lot_area")
FEATURE_DTYPES = {
    "building_age": "Int64",
    "building_type": "string",
    "zip_code": "string",
    "residential_unit_count": "Int64",
    "building_floor_area": "Float64",
    "lot_area": "Float64",
}


def read_development(path=DEVELOPMENT_CSV):
    data = pd.read_csv(path, dtype={**FEATURE_DTYPES, "sale_date": "string", "target": "Int64"})
    if tuple(data.columns) != ("sale_date", *FEATURE_NAMES, "target"):
        raise ValueError("Unexpected development CSV columns")
    data["sale_date"] = pd.to_datetime(data["sale_date"], format="%Y-%m-%d", errors="raise")
    if not data["sale_date"].between(pd.Timestamp(DEVELOPMENT_START), pd.Timestamp(DEVELOPMENT_END), inclusive="left").all():
        raise ValueError("Experiment data must contain only January–June 2025 sale dates")
    if not data["target"].isin([0, 1]).all():
        raise ValueError("Development targets must be 0 or 1")
    zip_codes = data["zip_code"]
    if not zip_codes.str.fullmatch(r"[0-9]{5}", na=False).all() or zip_codes.eq("00000").any():
        raise ValueError("Development ZIP codes must be valid five-digit PLUTO ZIP codes")
    return data


def expanding_folds(sale_dates, targets):
    """Return positional train/validation indices for March through June."""
    folds = []
    for month in range(3, 7):
        validation_start = pd.Timestamp(year=2025, month=month, day=1)
        validation_end = validation_start + pd.offsets.MonthBegin(1)
        train = np.flatnonzero(sale_dates.between(pd.Timestamp(DEVELOPMENT_START), validation_start, inclusive="left"))
        validation = np.flatnonzero(sale_dates.between(validation_start, validation_end, inclusive="left"))
        if set(targets.iloc[train]) != {0, 1} or set(targets.iloc[validation]) != {0, 1}:
            raise ValueError(f"Both classes are required in the {validation_start:%B} fold")
        folds.append((train, validation))
    return folds


def select_model_inputs(data, *, drop_lot_area=False):
    names = [name for name in FEATURE_NAMES if not (drop_lot_area and name == "lot_area")]
    return data.loc[:, names]


def _numeric_pipeline(*, log_areas, scale):
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if log_areas:
        steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def _categorical_array(values):
    return values.to_numpy(dtype=object, na_value=np.nan)


def build_preprocessor(feature_names, *, scale_numeric, log_areas=False):
    """Create an unfitted transformer to fit inside each model pipeline."""
    numeric = [name for name in feature_names if name not in CATEGORICAL]
    groups = []
    if log_areas:
        areas = [name for name in numeric if name in AREA_FEATURES]
        groups.append(("areas", _numeric_pipeline(log_areas=True, scale=scale_numeric), areas))
        numeric = [name for name in numeric if name not in AREA_FEATURES]
    groups.append(("numeric", _numeric_pipeline(log_areas=False, scale=scale_numeric), numeric))

    categories = Pipeline([
        ("normalize_missing", FunctionTransformer(_categorical_array, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    groups.append(("categorical", categories, [name for name in feature_names if name in CATEGORICAL]))
    return ColumnTransformer(groups, remainder="drop")


def score_prior_benchmark(data, folds, *, strategy):
    """Fit one benchmark per fold, using only its training labels."""
    dates = data["sale_date"]
    targets = data["target"].to_numpy(dtype=int)
    inputs = np.zeros((len(data), 1))  # The prior classifier does not use feature values.
    scores = []
    for train, validation in folds:
        model = DummyClassifier(strategy=strategy).fit(inputs[train], targets[train])
        class_one = model.classes_.tolist().index(1)
        probabilities = model.predict_proba(inputs[validation])[:, class_one]
        scores.append({
            "validation_month": dates.iloc[validation].min().strftime("%Y-%m"),
            "training_rows": len(train),
            "validation_rows": len(validation),
            "training_class_1_count": int(targets[train].sum()),
            "validation_class_1_count": int(targets[validation].sum()),
            "predicted_class_1_probability": float(probabilities[0]),
            "brier_loss": float(brier_score_loss(targets[validation], probabilities)),
        })
    return scores


def build_logistic_search(config, folds):
    search = config["search"]
    return _build_search(
        config, folds, LogisticRegression(**config["model"]),
        {"C": loguniform(search["c_min"], search["c_max"])},
    )


def build_forest_search(config, folds):
    return _build_search(
        config, folds, RandomForestClassifier(**config["model"]), config["search_space"],
    )


def _build_search(config, folds, estimator, space):
    search = config["search"]
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(config["features"], **config["preprocessing"])),
        ("model", estimator),
    ])
    # Cross-validation fits the entire pipeline separately on each training split.
    return RandomizedSearchCV(
        pipeline,
        {f"model__{name}": values for name, values in space.items()},
        n_iter=search["n_iter"], random_state=search["random_state"], n_jobs=search["n_jobs"],
        refit=search["refit"], scoring=search["scoring"], cv=folds, error_score="raise",
    )


def score_search(data, folds, config, search, references):
    inputs = select_model_inputs(data, drop_lot_area="lot_area" not in config["features"])
    if list(inputs.columns) != config["features"]:
        raise ValueError("Expected the approved features in order, with only lot area optional")
    targets = data["target"].to_numpy(dtype=int)
    search.fit(inputs, targets)
    best = search.best_index_
    scores = []
    for index, (train, validation) in enumerate(folds):
        scores.append({
            "validation_month": data["sale_date"].iloc[validation].min().strftime("%Y-%m"),
            "training_rows": len(train),
            "validation_rows": len(validation),
            "brier_loss": -float(search.cv_results_[f"split{index}_test_score"][best]),
        })
    loss = mean(fold["brier_loss"] for fold in scores)
    candidates = [
        {name.removeprefix("model__"): value for name, value in params.items()}
        for params in search.cv_results_["params"]
    ]
    result = {
        "folds": scores,
        "mean_brier_loss": loss,
        "fits": len(candidates) * search.n_splits_,
        "best_hyperparameters": {**candidates[best], **config["model"]},
    }
    if config["estimator"] == "LogisticRegression":
        result["sampled_c_values"] = [float(params["C"]) for params in candidates]
    else:
        result["sampled_candidates"] = candidates
    for name, reference in references.items():
        reference_loss = reference["mean_brier_loss"]
        result[f"{name}_mean_brier_loss"] = reference_loss
        result[f"improvement_over_{name}"] = reference_loss - loss
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    started = perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data = read_development(Path(config["dataset"]))
    folds = expanding_folds(data["sale_date"], data["target"])
    if config["estimator"] == "DummyClassifier" and config["strategy"] == "prior":
        scores = score_prior_benchmark(data, folds, strategy=config["strategy"])
        metrics = {
            "folds": scores,
            "mean_brier_loss": mean(fold["brier_loss"] for fold in scores),
            "fits": len(scores),
        }
    elif config["estimator"] in ("LogisticRegression", "RandomForestClassifier"):
        references = {
            name: json.loads(config_path.with_name(config[f"{name}_result"]).read_text(encoding="utf-8"))
            for name in ("benchmark", "logistic") if f"{name}_result" in config
        }
        if config["estimator"] == "LogisticRegression":
            search = build_logistic_search(config, folds)
        else:
            search = build_forest_search(config, folds)
        metrics = score_search(data, folds, config, search, references)
    else:
        raise ValueError("Unsupported experiment estimator or strategy")
    rerun = f'uv run --locked python -m assignment_4.run_experiment --config "{config_path.as_posix()}"'
    result = {
        "run": config["run"],
        "config": config_path.as_posix(),
        **metrics,
        "elapsed_seconds": perf_counter() - started,
        "rerun_command": rerun,
    }
    result_path = config_path.with_suffix(".result.json")
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Mean Brier loss: {result['mean_brier_loss']:.5f}")
    print(f"Saved {result_path.as_posix()}")


if __name__ == "__main__":
    main()
