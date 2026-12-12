import json
import math
import unittest
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterSampler

from assignment_4.features import FEATURE_NAMES, extract_features
from assignment_4.run_experiment import (
    FEATURE_DTYPES, build_forest_search, build_logistic_search, build_preprocessor, expanding_folds, read_development,
    score_prior_benchmark, select_model_inputs,
)


class FoldTests(unittest.TestCase):
    def test_month_boundaries_and_positions(self):
        dates = pd.Series(pd.date_range("2025-01-01", "2025-06-01", freq="MS").repeat(2))
        targets = pd.Series([0, 1] * 6)
        order = np.arange(len(dates))[::-1]
        dates, targets = dates.iloc[order], targets.iloc[order]
        folds = expanding_folds(dates, targets)
        self.assertEqual([(len(train), len(valid)) for train, valid in folds],
                         [(4, 2), (6, 2), (8, 2), (10, 2)])
        for month, (train, valid) in enumerate(folds, start=3):
            self.assertLess(dates.iloc[train].max(), dates.iloc[valid].min())
            self.assertEqual(set(dates.iloc[valid].dt.month), {month})
        validation = np.concatenate([valid for _, valid in folds])
        np.testing.assert_array_equal(np.sort(validation), np.flatnonzero(dates.dt.month.ge(3)))

    def test_requires_both_classes_in_train_and_validation(self):
        dates = pd.Series(pd.date_range("2025-01-01", "2025-06-01", freq="MS").repeat(2))
        for missing_class in (slice(0, 4), slice(4, 6)):
            targets = pd.Series([0, 1] * 6)
            targets.iloc[missing_class] = 0
            with self.assertRaisesRegex(ValueError, "Both classes"):
                expanding_folds(dates, targets)


class PriorBenchmarkTests(unittest.TestCase):
    def test_each_fold_uses_its_own_training_prior(self):
        data = pd.DataFrame({
            "sale_date": pd.to_datetime([
                "2025-01-01", "2025-02-01", "2025-03-01", "2025-03-02", "2025-04-01",
            ]),
            "target": [0, 1, 1, 1, 0],
        })
        folds = [(np.arange(2), np.arange(2, 4)), (np.arange(4), np.array([4]))]
        first, second = score_prior_benchmark(data, folds, strategy="prior")
        self.assertEqual(first["predicted_class_1_probability"], 0.5)
        self.assertEqual(first["brier_loss"], 0.25)
        self.assertEqual(second["predicted_class_1_probability"], 0.75)
        self.assertEqual(second["brier_loss"], 0.5625)


class ForestSearchTests(unittest.TestCase):
    def test_saved_forest_config_builds_the_approved_search(self):
        path = Path(__file__).with_name("experiments") / "02_random_forest.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        folds = [(np.array([0, 1]), np.array([2, 3]))]
        search = build_forest_search(config, folds)
        self.assertIs(search.cv, folds)
        self.assertEqual((search.n_iter, search.random_state, search.n_jobs), (16, 42, 2))
        self.assertEqual(search.scoring, "neg_brier_score")
        self.assertFalse(search.refit)
        self.assertEqual(search.estimator.named_steps["model"].n_jobs, 1)
        preprocessor = search.estimator.named_steps["preprocess"]
        self.assertEqual(list(preprocessor.transformers[0][1].named_steps), ["impute"])
        candidates = list(ParameterSampler(search.param_distributions, search.n_iter, random_state=42))
        self.assertEqual(len({tuple(sorted(params.items())) for params in candidates}), 16)


class HandoffTests(unittest.TestCase):
    def test_jewel_avenue_matches_frozen_pipeline(self):
        artifacts = Path(__file__).with_name("artifacts")
        example = json.loads((artifacts / "jewel_avenue_example.json").read_text(encoding="utf-8"))
        model_version = example["model_version"]
        metadata = json.loads((artifacts / f"{model_version}.metadata.json").read_text(encoding="utf-8"))
        model_path = artifacts / f"{model_version}.joblib"
        with model_path.open("rb") as stream:
            model_hash = file_digest(stream, "sha256").hexdigest()
        self.assertEqual(model_hash, metadata["model_sha256"])
        self.assertEqual(model_hash, example["model_sha256"])
        self.assertEqual(model_version, metadata["model_version"])
        self.assertEqual(example["pluto_version"], metadata["pluto_version"])
        self.assertEqual(example["classification_threshold"], metadata["classification_threshold"])
        self.assertEqual(example["tolerance"], {"absolute": 1e-12, "relative": 0})

        actual = extract_features(example["raw_pluto_inputs"], example["proposed_sale_date"])
        expected = example["extracted_features"]
        order = example["feature_order"]
        self.assertEqual(list(actual), order)
        self.assertEqual(list(expected), order)
        self.assertEqual(order, metadata["features"])
        for name in order:
            with self.subTest(feature=name):
                self.assertIs(type(actual[name]), type(expected[name]))
                if isinstance(expected[name], float):
                    self.assertTrue(math.isclose(actual[name], expected[name], abs_tol=1e-12, rel_tol=0))
                else:
                    self.assertEqual(actual[name], expected[name])

        pipeline = joblib.load(model_path)
        self.assertEqual(pipeline.feature_names_in_.tolist(), order)
        inputs = pd.DataFrame([actual], columns=order).astype(FEATURE_DTYPES)
        probability = float(pipeline.predict_proba(inputs)[0, pipeline.classes_.tolist().index(1)])
        self.assertTrue(math.isclose(probability, example["class_1_probability"], abs_tol=1e-12, rel_tol=0))
        self.assertEqual(int(probability >= metadata["classification_threshold"]), example["predicted_class"])


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame([
            [10, "A1", "01234", 1, 10, 30],
            [30, "A2", "11375", 3, 30, 90],
            [None, None, "11375", None, None, None],
        ], columns=FEATURE_NAMES).astype(FEATURE_DTYPES)
        self.validation = pd.DataFrame([
            [None, "Z9", "99999", None, None, None],
            [999, "A1", "01234", 99, 9999, 9999],
            [20, None, "11375", 2, 20, 60],
        ], columns=FEATURE_NAMES).astype(FEATURE_DTYPES)

    def test_keeps_zip_as_text_and_excludes_date_and_target(self):
        data = self.train.assign(sale_date="2025-01-02", target=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sales.csv"
            data.loc[:, ["sale_date", *FEATURE_NAMES, "target"]].to_csv(path, index=False)
            loaded = read_development(path)
        self.assertEqual(loaded.loc[0, "zip_code"], "01234")
        self.assertEqual(tuple(select_model_inputs(loaded)), FEATURE_NAMES)
        self.assertEqual(tuple(select_model_inputs(loaded, drop_lot_area=True)), FEATURE_NAMES[:-1])

    def test_training_only_imputation_scaling_and_category_encoding(self):
        preprocessor = build_preprocessor(FEATURE_NAMES, scale_numeric=True)
        preprocessor.fit(self.train)
        transformed = preprocessor.transform(self.validation)
        numeric = preprocessor.named_transformers_["numeric"]
        np.testing.assert_allclose(numeric["impute"].statistics_, [20, 2, 20, 60])
        np.testing.assert_allclose(numeric["scale"].mean_, [20, 2, 20, 60])
        columns = preprocessor.output_indices_
        np.testing.assert_allclose(transformed[0, columns["numeric"]], 0)
        categories = transformed[:, columns["categorical"]]
        np.testing.assert_array_equal(categories[0], 0)
        self.assertTrue(np.isin(categories, [0, 1]).all())
        np.testing.assert_array_equal(categories.sum(axis=1), [0, 2, 2])

    def test_run_03_imputes_then_logs_then_scales_areas(self):
        preprocessor = build_preprocessor(FEATURE_NAMES, scale_numeric=True, log_areas=True)
        preprocessor.fit(self.train)
        areas = preprocessor.named_transformers_["areas"]
        self.assertEqual(list(areas.named_steps), ["impute", "log1p", "scale"])
        values = np.log1p([[10, 30], [30, 90], [20, 60]])
        expected = (np.log1p([20, 60]) - values.mean(axis=0)) / values.std(axis=0)
        np.testing.assert_allclose(preprocessor.transform(self.validation)[0, :2], expected)

    def test_run_03_changes_only_area_preprocessing_and_reuses_c_values(self):
        directory = Path(__file__).with_name("experiments")
        baseline = json.loads((directory / "01_logistic.json").read_text(encoding="utf-8"))
        variant = json.loads((directory / "03_logistic_log_areas.json").read_text(encoding="utf-8"))
        for key in ("dataset", "estimator", "features", "model", "search"):
            self.assertEqual(variant[key], baseline[key])
        self.assertEqual(variant["preprocessing"], {**baseline["preprocessing"], "log_areas": True})
        result = json.loads((directory / variant["logistic_result"]).read_text(encoding="utf-8"))
        search = build_logistic_search(variant, [])
        candidates = ParameterSampler(search.param_distributions, search.n_iter, random_state=search.random_state)
        self.assertEqual([params["model__C"] for params in candidates], result["sampled_c_values"])

    def test_run_04_drops_only_lot_area_and_reuses_c_values(self):
        directory = Path(__file__).with_name("experiments")
        baseline = json.loads((directory / "01_logistic.json").read_text(encoding="utf-8"))
        variant = json.loads((directory / "04_logistic_no_lot_area.json").read_text(encoding="utf-8"))
        for key in ("dataset", "estimator", "preprocessing", "model", "search"):
            self.assertEqual(variant[key], baseline[key])
        self.assertEqual(variant["features"], [name for name in baseline["features"] if name != "lot_area"])
        result = json.loads((directory / variant["logistic_result"]).read_text(encoding="utf-8"))
        search = build_logistic_search(variant, [])
        candidates = ParameterSampler(search.param_distributions, search.n_iter, random_state=search.random_state)
        self.assertEqual([params["model__C"] for params in candidates], result["sampled_c_values"])

    def test_forest_keeps_numerical_scale(self):
        preprocessor = build_preprocessor(FEATURE_NAMES, scale_numeric=False)
        preprocessor.fit(self.train)
        numeric = preprocessor.output_indices_["numeric"]
        np.testing.assert_allclose(preprocessor.transform(self.validation)[0, numeric], [20, 2, 20, 60])

    def test_logistic_search_fits_preprocessor_only_on_training_rows(self):
        config_path = Path(__file__).with_name("experiments") / "01_logistic.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["search"].update(n_jobs=1, n_iter=1)
        inputs = pd.concat([self.train, self.validation], ignore_index=True)
        targets = np.array([0, 1, 0, 1, 0, 1])
        folds = [(np.arange(0, 2), np.arange(2, 4)), (np.arange(0, 4), np.arange(4, 6))]
        fit_rows = []
        original = ColumnTransformer.fit_transform

        def track_fit(transformer, frame, y=None, **params):
            fit_rows.append(frame.index.tolist())
            return original(transformer, frame, y, **params)

        with patch.object(ColumnTransformer, "fit_transform", track_fit):
            search = build_logistic_search(config, folds).fit(inputs, targets)
        self.assertEqual(fit_rows, [[0, 1], [0, 1, 2, 3]])
        self.assertFalse(hasattr(search, "best_estimator_"))
