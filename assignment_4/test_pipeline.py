import unittest
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import Workbook

from assignment_4.build_dataset import (
    build_feature_rows, eligible_sales, label_sales, read_sales, write_development_csv,
)
from assignment_4.features import extract_features


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.pluto = pd.DataFrame(
            [("QN", 1, lot, zip_code) for lot, zip_code in
             [(1, "11375"), (2, None), (3, "bad"), (4, "00000")]],
            columns=["borough", "block", "lot", "pluto_zip"],
        )

    def test_filters_and_uses_matched_zip(self):
        sales = pd.DataFrame(
            [(4, "03 HOME", 10_000, 1, 1, "99999"),
             (4, "01 HOME", 9_999, 1, 1, "11375"),
             (4, "04 OTHER", 10_000, 1, 1, "11375"),
             (4, "01 HOME", 10_000, 1, 9, "11375"),
             (4, "01 HOME", 10_000, 1, 2, "11375"),
             (4, "01 HOME", 10_000, 1, 3, "11375"),
             (4, "01 HOME", 10_000, 1, 4, "11375"),
             (3, "01 HOME", 10_000, 1, 1, "11375")],
            columns=["BOROUGH", "BUILDING CLASS CATEGORY", "SALE PRICE", "BLOCK", "LOT", "ZIP CODE"],
        )
        eligible, counts = eligible_sales(sales, self.pluto)
        self.assertEqual(eligible["pluto_zip"].tolist(), ["11375"])
        self.assertEqual(counts["Unmatched to PLUTO"], 1)
        self.assertEqual(counts["Missing or invalid PLUTO ZIP"], 3)

    def test_repeat_sales_stay_and_duplicate_pluto_key_fails(self):
        sales = pd.DataFrame(
            [(4, "01 HOME", 10_000, "001", "01", day) for day in (1, 2, 2)],
            columns=["BOROUGH", "BUILDING CLASS CATEGORY", "SALE PRICE", "BLOCK", "LOT", "SALE DATE"],
        )
        eligible, counts = eligible_sales(sales, self.pluto)
        self.assertEqual(len(eligible), 3)
        self.assertEqual(counts["Exact repeated rows flagged (kept)"], 1)
        duplicate_pluto = pd.concat([self.pluto, self.pluto.iloc[:1]])
        with self.assertRaises(pd.errors.MergeError):
            eligible_sales(sales, duplicate_pluto)

    def test_development_date_boundary(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sales.xlsx"
            workbook = Workbook()
            workbook.active.title = "QUEENS"
            workbook.active.append(["BOROUGH", "SALE DATE"])
            for day in (datetime(2024, 12, 31), datetime(2025, 1, 1),
                        datetime(2025, 6, 30), datetime(2025, 7, 1)):
                workbook.active.append([4, day])
            workbook.save(path)
            sales = read_sales(path, date(2025, 1, 1), date(2025, 7, 1))
        self.assertEqual(sales["SALE DATE"].dt.date.tolist(),
                         [date(2025, 1, 1), date(2025, 6, 30)])


class LabelTests(unittest.TestCase):
    columns = ["pluto_zip", "SALE DATE", "SALE PRICE"]

    def test_zip_date_and_label_boundaries(self):
        history = pd.DataFrame(
            [("11375", date(2024, 6, 15), 100_000)] * 19
            + [("11375", date(2024, 6, 14), 900_000),
               ("11375", date(2025, 6, 14), 120_000),
               ("11376", date(2025, 6, 14), 900_000)],
            columns=self.columns,
        )
        candidates = pd.DataFrame(
            [("11375", datetime(2025, 6, 15, 8), 90_000),
             ("11375", datetime(2025, 6, 15, 12), 100_000),
             ("11375", datetime(2025, 6, 15, 16), 110_000),
             ("11375", datetime(2025, 6, 16), 900_000)],
            columns=self.columns,
        )
        result = label_sales(history, candidates).iloc[:3]
        self.assertEqual(result["comparison_count"].tolist(), [20, 20, 20])
        self.assertEqual(result["comparison_median"].tolist(), [100_000] * 3)
        self.assertEqual(result["target"].tolist(), [0, 0, 1])

    def test_minimum_and_odd_even_medians(self):
        candidates = pd.DataFrame(
            [("11375", date(2025, 2, 1), 100_010.5)], columns=self.columns,
        )
        for count, expected_median, expected_target in (
            (19, None, None), (20, 100_009.5, 1), (21, 100_010, 1),
        ):
            with self.subTest(count=count):
                history = pd.DataFrame(
                    [("11375", date(2024, 8, 1), 100_000 + offset)
                     for offset in range(count)], columns=self.columns,
                )
                result = label_sales(history, candidates).iloc[0]
                self.assertEqual(result["comparison_count"], count)
                if expected_median is None:
                    self.assertTrue(pd.isna(result["comparison_median"]))
                    self.assertTrue(pd.isna(result["target"]))
                else:
                    self.assertEqual(result["comparison_median"], expected_median)
                    self.assertEqual(result["target"], expected_target)

    def test_later_holdout_sale_can_use_earlier_eligible_holdout_sale(self):
        history = pd.DataFrame(
            [("11375", date(2024, 9, 1), 100_000)] * 19, columns=self.columns,
        )
        candidates = pd.DataFrame(
            [("11375", date(2025, 7, 1), 110_000), ("11375", date(2025, 8, 1), 120_000)],
            columns=self.columns,
        )
        result = label_sales(history, candidates)
        self.assertEqual(result["comparison_count"].tolist(), [19, 20])
        self.assertTrue(pd.isna(result.iloc[0]["target"]))
        self.assertEqual(result.iloc[1]["comparison_median"], 100_000)
        self.assertEqual(result.iloc[1]["target"], 1)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.lot = {
            "yearbuilt": "2000", "bldgclass": " a3 ", "zipcode": "01234",
            "unitsres": "2.0", "bldgarea": "2100.5", "lotarea": "5000",
        }

    def test_exact_schema_types_and_repeatability(self):
        result = extract_features(self.lot, date(2025, 6, 15))
        self.assertEqual(list(result), [
            "building_age", "building_type", "zip_code", "residential_unit_count",
            "building_floor_area", "lot_area",
        ])
        self.assertEqual(list(result.values()), [25, "A3", "01234", 2, 2100.5, 5000.0])
        self.assertEqual([type(value) for value in result.values()], [int, str, str, int, float, float])
        self.assertEqual(result, extract_features(self.lot, "2025-06-15"))
        self.assertEqual(result, extract_features(self.lot, date(2025, 6, 15)))

    def test_missing_zero_and_invalid_fields(self):
        for lot in ({}, {"yearbuilt": 0, "bldgclass": "A-3", "zipcode": "00000",
                         "unitsres": 0, "bldgarea": 0, "lotarea": -1},
                    {"yearbuilt": 2026, "bldgclass": " ", "zipcode": "1234",
                     "unitsres": "1.5", "bldgarea": float("inf"), "lotarea": float("nan")}):
            self.assertEqual(list(extract_features(lot, "2025-06-15").values()), [None] * 6)
        self.assertEqual(extract_features({"yearbuilt": 2025}, "2025-06-15")["building_age"], 0)

    def test_a8_preserves_type_age_and_zip(self):
        lot = dict(self.lot, bldgclass=" a8 ")
        result = extract_features(lot, "2025-06-15")
        self.assertEqual(list(result.values()), [25, "A8", "01234", None, None, None])

    def test_rejects_invalid_dates(self):
        for value in (None, "2025-02-29", "2025-13-01", "20250615", 2025, pd.NaT):
            with self.subTest(value=value), self.assertRaises(ValueError):
                extract_features(self.lot, value)

    def test_build_rejects_missing_or_invalid_zip(self):
        for zip_code in (None, "00000", "1234"):
            sale = dict(self.lot, pluto_zip=zip_code)
            sale["SALE DATE"] = date(2025, 6, 15)
            with self.subTest(zip_code=zip_code), self.assertRaisesRegex(ValueError, "PLUTO ZIP"):
                build_feature_rows(pd.DataFrame([sale]))


class ExportTests(unittest.TestCase):
    def test_export_preserves_schema_and_keeps_audit_fields_out(self):
        lot = {"zipcode": "01234", "yearbuilt": 2000, "unitsres": 1}
        labeled = pd.DataFrame({
            "SALE DATE": [datetime(2025, 6, 30)], "target": [1],
            "SALE PRICE": [150_000], "comparison_count": [20], "comparison_median": [100_000],
        })
        with TemporaryDirectory() as directory:
            path = Path(directory) / "processed" / "development.csv"
            write_development_csv(path, labeled, [extract_features(lot, date(2025, 6, 30))])
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines, [
            "sale_date,building_age,building_type,zip_code,residential_unit_count,building_floor_area,lot_area,target",
            "2025-06-30,25,,01234,1,,,1",
        ])

    def test_export_rejects_out_of_range_date(self):
        labeled = pd.DataFrame({"SALE DATE": [datetime(2025, 7, 1)], "target": [1]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "development.csv"
            with self.assertRaisesRegex(ValueError, "outside"):
                write_development_csv(path, labeled, [])
            self.assertFalse(path.exists())
