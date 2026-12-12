"""Explain the frozen model and measure drift without scoring the holdout."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from assignment_4.build_dataset import DEVELOPMENT_END, RAW_DATA, read_pluto
from assignment_4.build_final_dataset import FULL_YEAR_CSV, ROOT, VERIFICATION, verify_frozen_files
from assignment_4.features import extract_features
from assignment_4.freeze_model import _sha256
from assignment_4.run_experiment import FEATURE_DTYPES, read_development


def _original_feature(transformed_name):
    name = transformed_name.split("__", 1)[1]
    for feature in ("building_type", "zip_code"):
        if name.startswith(f"{feature}_"):
            return feature
    return name


def explain(metadata, development):
    pipeline = joblib.load(ROOT / metadata["model_artifact"])
    preprocessor = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    features = metadata["features"]
    transformed = preprocessor.transform(development[features])
    reference = np.asarray(transformed.mean(axis=0)).ravel()

    pluto = read_pluto(RAW_DATA / "pluto_24v2.csv")
    lot, = pluto.loc[pluto["block"].eq(2220) & pluto["lot"].eq(44)].rename(
        columns={"pluto_zip": "zipcode"},
    ).to_dict("records")
    sale_date = "2025-06-15"
    example = pd.DataFrame([extract_features(lot, sale_date)]).astype(FEATURE_DTYPES)
    transformed_example = preprocessor.transform(example[features])
    if hasattr(transformed_example, "toarray"):
        transformed_example = transformed_example.toarray()
    differences = (np.asarray(transformed_example).ravel() - reference) * coefficients
    contributions = dict.fromkeys(features, 0.0)
    for name, value in zip(names, differences, strict=True):
        contributions[_original_feature(name)] += float(value)
    reference_log_odds = float(intercept + reference @ coefficients)
    log_odds = reference_log_odds + sum(contributions.values())
    reconstructed = float(expit(log_odds))
    class_one = pipeline.classes_.tolist().index(1)
    predicted = float(pipeline.predict_proba(example[features])[0, class_one])
    if not np.isclose(reconstructed, predicted, atol=1e-12, rtol=0):
        raise ValueError("Jewel Avenue probability differs from contribution reconstruction")

    weights = dict(zip(names.tolist(), coefficients.tolist(), strict=True))
    contrasts = {}
    for feature, first, second in (("building_type", "A3", "A1"), ("zip_code", "11375", "11373")):
        difference = weights[f"categorical__{feature}_{first}"] - weights[f"categorical__{feature}_{second}"]
        contrasts[f"{feature}: {first} vs {second}"] = {"log_odds_difference": difference,
                                                          "odds_ratio": float(np.exp(difference))}
    return {
        "intercept": intercept,
        "global_coefficients": weights,
        "categorical_contrasts": contrasts,
        "reference_transformed_means": dict(zip(names.tolist(), reference.tolist(), strict=True)),
        "local_example": {
            "property": "108-47 Jewel Avenue", "sale_date": sale_date, "features": example.iloc[0].to_dict(),
            "reference_log_odds": reference_log_odds, "reference_probability": float(expit(reference_log_odds)),
            "contributions_log_odds": contributions, "prediction_log_odds": log_odds,
            "reconstructed_probability": reconstructed, "pipeline_probability": predicted,
            "absolute_error": abs(reconstructed - predicted), "absolute_tolerance": 1e-12,
        },
    }


def psi_counts(development, holdout, buckets):
    first = development.value_counts().reindex(buckets, fill_value=0)
    second = holdout.value_counts().reindex(buckets, fill_value=0)
    if first.sum() != len(development) or second.sum() != len(holdout):
        raise ValueError("A row was not assigned to a PSI bucket")
    p = (first + 0.5) / (first.sum() + 0.5 * len(buckets))
    q = (second + 0.5) / (second.sum() + 0.5 * len(buckets))
    terms = (q - p) * np.log(q / p)
    return {"psi": float(terms.sum()), "buckets": [
        {"bucket": bucket, "development_count": int(first[bucket]), "holdout_count": int(second[bucket]),
         "development_share": float(first[bucket] / first.sum()), "holdout_share": float(second[bucket] / second.sum()),
         "psi_contribution": float(terms[bucket])}
        for bucket in buckets
    ]}


def numeric_psi(development, holdout):
    boundaries = sorted(set(development.dropna().quantile([0.2, 0.4, 0.6, 0.8]).tolist()))
    edges = [-np.inf, *boundaries, np.inf]
    labels = [f"({left:g}, {right:g}]" for left, right in zip(edges, edges[1:])]
    first = pd.cut(development, edges, labels=labels).astype("string").fillna("missing")
    second = pd.cut(holdout, edges, labels=labels).astype("string").fillna("missing")
    return {"inner_boundaries": boundaries, **psi_counts(first, second, [*labels, "missing"])}


def zip_psi(development, holdout):
    categories = sorted(development.dropna().unique().tolist())
    first = development.fillna("missing")
    second = holdout.where(holdout.isin(categories) | holdout.isna(), "unseen").fillna("missing")
    return psi_counts(first, second, [*categories, "unseen", "missing"])


def main():
    metadata = verify_frozen_files()
    experiments = Path(__file__).resolve().with_name("experiments")
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    evaluation = json.loads((experiments / "03_logistic_log_areas.holdout.json").read_text(encoding="utf-8"))
    if (_sha256(FULL_YEAR_CSV) != verification["full_year_csv_sha256"]
            or verification != evaluation["dataset_verification"]
            or metadata["model_sha256"] != evaluation["model_sha256"]):
        raise ValueError("Saved evaluation does not match the verified dataset and model")
    prediction_path = ROOT / evaluation["predictions"]
    if _sha256(prediction_path) != evaluation["predictions_sha256"]:
        raise ValueError("Saved prediction hash mismatch")

    development = read_development()
    year = pd.read_csv(FULL_YEAR_CSV, dtype=FEATURE_DTYPES, parse_dates=["sale_date"])
    holdout = year.loc[year["sale_date"].ge(pd.Timestamp(DEVELOPMENT_END))].sort_values("sale_date", kind="stable")
    predictions = pd.read_csv(prediction_path, parse_dates=["sale_date"])
    if len(holdout) != evaluation["rows"] or not np.array_equal(
        holdout[["sale_date", "target"]].to_numpy(), predictions[["sale_date", "target"]].to_numpy(),
    ):
        raise ValueError("Holdout rows differ from the saved predictions")

    review = json.loads((experiments / "03_logistic_log_areas.review.json").read_text(encoding="utf-8"))
    analysis = {
        "model_version": metadata["model_version"], "model_fits": 0, "holdout_scoring_calls": 0,
        "development_brier": {"mean_monthly": review["mean_monthly_brier_loss"], "pooled": review["pooled_brier_loss"]},
        "holdout_brier": evaluation["model"]["brier_loss"],
        "explainability": explain(metadata, development),
        "class_counts": {
            name: {str(label): int(count) for label, count in rows["target"].value_counts().sort_index().items()}
            for name, rows in (("development", development), ("holdout", holdout))
        },
        "psi_method": {
            "numeric_bins": "Development nonmissing quintiles. Duplicate cuts collapse. Intervals are open on the left and closed on the right, with infinite outer bounds.",
            "zip_buckets": "One bucket per development ZIP and a separate unseen bucket.",
            "missing_bucket": "Separate bucket for each feature.",
            "zero_counts": "Add 0.5 to every bucket in both splits before normalizing. Displayed counts and shares are unsmoothed.",
            "formula": "Sum (holdout share - development share) * ln(holdout share / development share) over smoothed buckets.",
        },
        "psi": {name: numeric_psi(development[name], holdout[name]) for name in ("building_floor_area", "lot_area")},
        "rerun_command": "uv run --locked python -B -m assignment_4.analyze_results",
    }
    analysis["psi"]["zip_code"] = zip_psi(development["zip_code"], holdout["zip_code"])
    path = experiments / "03_logistic_log_areas.analysis.json"
    path.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
