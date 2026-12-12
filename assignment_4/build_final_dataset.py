"""Build the approved full-year dataset and verify it before model scoring."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from assignment_4.build_dataset import (
    DEVELOPMENT_CSV, DEVELOPMENT_END, DEVELOPMENT_START, RAW_DATA, build_feature_rows,
    eligible_sales, label_sales, read_pluto, read_sales, write_development_csv, write_labeled_csv,
)
from assignment_4.freeze_model import _sha256


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "assignment_4/artifacts/queens-2025-run03-v1.metadata.json"
FULL_YEAR_CSV = DEVELOPMENT_CSV.with_name("full_year_2025.csv")
VERIFICATION = FULL_YEAR_CSV.with_suffix(".verification.json")
YEAR_END = date(2026, 1, 1)


def verify_frozen_files():
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    for path, expected in (
        (ROOT / metadata["freeze_config"], metadata["freeze_config_sha256"]),
        (ROOT / metadata["model_artifact"], metadata["model_sha256"]),
        (DEVELOPMENT_CSV, metadata["development_csv_sha256"]),
    ):
        if _sha256(path) != expected:
            raise ValueError(f"Hash mismatch for {path.name}")
    return metadata


def main():
    metadata = verify_frozen_files()
    pluto = read_pluto(RAW_DATA / "pluto_24v2.csv")
    history, _ = eligible_sales(
        read_sales(RAW_DATA / "2024_queens.xlsx", date(2024, 1, 1), DEVELOPMENT_START), pluto,
    )
    candidates, counts = eligible_sales(
        read_sales(RAW_DATA / "2025_queens.xlsx", DEVELOPMENT_START, YEAR_END), pluto,
    )
    audited = label_sales(history, candidates)
    labeled = audited.dropna(subset="target")
    development_mask = pd.to_datetime(labeled["SALE DATE"]).dt.date.lt(DEVELOPMENT_END)
    development = labeled.loc[development_mask]
    holdout = labeled.loc[~development_mask]

    expected = {"eligible_2025": 7908, "labeled_2025": 7894, "development_rows": 3750,
                "development_class_1_share": "54.1%", "holdout_rows": 4144, "holdout_class_1_share": "53.1%"}
    actual = {"eligible_2025": len(candidates), "labeled_2025": len(labeled),
              "development_rows": len(development), "development_class_1_share": f"{development['target'].mean():.1%}",
              "holdout_rows": len(holdout), "holdout_class_1_share": f"{holdout['target'].mean():.1%}"}
    for name, value in actual.items():
        print(f"{name}: expected {expected[name]}, actual {value}")
    if actual != expected:
        raise ValueError("Full-year counts differ from the course references. Stop before scoring.")

    with TemporaryDirectory(dir=DEVELOPMENT_CSV.parent) as work:
        rebuilt = Path(work) / "development.csv"
        write_development_csv(rebuilt, development, build_feature_rows(development))
        if rebuilt.read_bytes() != DEVELOPMENT_CSV.read_bytes():
            raise ValueError("Rebuilt January–June rows differ from the frozen development CSV. Stop before scoring.")

    write_labeled_csv(FULL_YEAR_CSV, labeled, build_feature_rows(labeled), end=YEAR_END)
    verification = {
        "expected": expected, "actual": actual, "join_counts": counts,
        "development_byte_identical": True,
        "development_csv_sha256": metadata["development_csv_sha256"],
        "freeze_config_sha256": metadata["freeze_config_sha256"],
        "model_sha256": metadata["model_sha256"],
        "full_year_csv_sha256": _sha256(FULL_YEAR_CSV),
        "holdout_class_1_count": int(holdout["target"].sum()),
        "development_class_1_count": int(development["target"].sum()),
        "rebuild_command": "uv run --locked python -m assignment_4.build_final_dataset",
    }
    VERIFICATION.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print("January–June reproduces the frozen development CSV byte for byte.")


if __name__ == "__main__":
    main()
