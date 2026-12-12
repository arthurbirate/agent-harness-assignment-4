"""Build and audit target labels for the development sales."""

from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from openpyxl import load_workbook

from assignment_4.features import FEATURE_NAMES, extract_features


RAW_DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
DEVELOPMENT_CSV = RAW_DATA.parent / "processed" / "development.csv"
DEVELOPMENT_START = date(2025, 1, 1)
DEVELOPMENT_END = date(2025, 7, 1)
LOT_KEY = ["borough", "block", "lot"]


def read_sales(path, start, end):
    """Keep only rows within the requested date range before using sale fields."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = next(sheet for sheet in workbook if sheet.title.casefold() == "queens")
        rows = sheet.values
        for row in rows:
            headers = [" ".join(str(value).split()).upper() for value in row]
            if "SALE DATE" in headers and "BOROUGH" in headers:
                break
        else:
            raise ValueError(f"Sales header not found in {path.name}")

        date_column = headers.index("SALE DATE")
        records = []
        for row in rows:
            sale_date = row[date_column]
            if isinstance(sale_date, datetime):
                sale_date = sale_date.date()
            if isinstance(sale_date, date) and start <= sale_date < end:
                records.append(row)
        return pd.DataFrame(records, columns=headers)
    finally:
        workbook.close()


def normalize_lot_number(values):
    numbers = pd.to_numeric(values, errors="coerce")
    return numbers.where(numbers.gt(0) & numbers.mod(1).eq(0)).astype("Int64")


def read_pluto(path):
    columns = LOT_KEY + ["zipcode", "yearbuilt", "bldgclass", "unitsres", "bldgarea", "lotarea"]
    pluto = pd.read_csv(path, usecols=columns, dtype="string")
    pluto = pluto.loc[pluto["borough"].str.strip().str.upper().eq("QN")].copy()
    pluto["borough"] = "QN"
    for field in ("block", "lot"):
        pluto[field] = normalize_lot_number(pluto[field])
    pluto = pluto.dropna(subset=LOT_KEY)
    return pluto.rename(columns={"zipcode": "pluto_zip"})


def eligible_sales(sales, pluto):
    """Apply the same filters to history and development sales."""
    counts = {"In date range": len(sales)}
    queens = pd.to_numeric(sales["BOROUGH"], errors="coerce").eq(4)
    sales = sales.loc[queens]
    counts["Queens"] = len(sales)
    category = sales["BUILDING CLASS CATEGORY"].astype("string").str.strip().str[:2]
    sales = sales.loc[category.isin(["01", "02", "03"])]
    counts["Categories 01–03"] = len(sales)
    price = pd.to_numeric(sales["SALE PRICE"], errors="coerce")
    sales = sales.loc[price.ge(10_000)].copy()
    counts["Price at least $10,000"] = len(sales)

    # Matching fields alone cannot establish that two transactions are copies.
    counts["Exact repeated rows flagged (kept)"] = int(sales.duplicated().sum())
    sales["borough"] = "QN"
    for field in ("block", "lot"):
        sales[field] = normalize_lot_number(sales[field.upper()])

    joined = sales.merge(pluto, on=LOT_KEY, how="left", validate="many_to_one", indicator=True)
    if len(joined) != len(sales):
        raise ValueError("PLUTO join changed the number of sale rows")
    matched = joined.loc[joined["_merge"].eq("both")].drop(columns="_merge")
    counts["Matched to PLUTO"] = len(matched)
    counts["Unmatched to PLUTO"] = len(joined) - len(matched)

    zip_code = matched["pluto_zip"].astype("string").str.strip()
    valid_zip = zip_code.str.fullmatch(r"[0-9]{5}", na=False) & zip_code.ne("00000")
    eligible = matched.loc[valid_zip].copy()
    eligible["pluto_zip"] = zip_code.loc[valid_zip]
    counts["Valid PLUTO ZIP (eligible)"] = len(eligible)
    counts["Missing or invalid PLUTO ZIP"] = len(matched) - len(eligible)
    return eligible, counts


def label_sales(history, candidates):
    """Attach comparison counts, medians, and labels to development candidates."""
    columns = ["pluto_zip", "SALE DATE", "SALE PRICE"]
    pool = pd.concat([history[columns], candidates[columns]], ignore_index=True)
    pool["SALE DATE"] = pd.to_datetime(pool["SALE DATE"]).dt.normalize()
    pool["SALE PRICE"] = pd.to_numeric(pool["SALE PRICE"], errors="raise")
    by_zip = {
        zip_code: group.sort_values("SALE DATE")
        for zip_code, group in pool.groupby("pluto_zip")
    }
    audit = []
    for zip_code, sale_date, sale_price in candidates[columns].itertuples(index=False, name=None):
        group = by_zip[zip_code]
        sale_day = pd.Timestamp(sale_date).normalize()
        start = sale_day - pd.DateOffset(months=12)
        # Left insertion at both bounds includes the start and excludes the entire sale day.
        first, stop = group["SALE DATE"].searchsorted([start, sale_day], side="left")
        prices = group["SALE PRICE"].iloc[first:stop]
        if len(prices) < 20:
            audit.append((len(prices), None, None))
            continue
        median = prices.median()
        audit.append((len(prices), median, int(float(sale_price) > median)))

    results = candidates.copy()
    results["comparison_count"] = pd.array([row[0] for row in audit], dtype="Int64")
    results["comparison_median"] = pd.array([row[1] for row in audit], dtype="Float64")
    results["target"] = pd.array([row[2] for row in audit], dtype="Int64")
    return results


def load_development_sales():
    pluto = read_pluto(RAW_DATA / "pluto_24v2.csv")
    periods = (
        ("2024_queens.xlsx", date(2024, 1, 1), DEVELOPMENT_START),
        ("2025_queens.xlsx", DEVELOPMENT_START, DEVELOPMENT_END),
    )
    datasets = []
    for filename, start, end in periods:
        sales = read_sales(RAW_DATA / filename, start, end)
        eligible, counts = eligible_sales(sales, pluto)
        print(f"\n{start} to {end} (end excluded)")
        for stage, count in counts.items():
            print(f"{stage}: {count:,}")
        datasets.append(eligible)
    return datasets[0], datasets[1]


def build_feature_rows(labeled):
    """Extract model inputs from labeled sales, preserving their row order."""
    lots = labeled[["yearbuilt", "bldgclass", "pluto_zip", "unitsres", "bldgarea", "lotarea"]]
    lots = lots.rename(columns={"pluto_zip": "zipcode"})
    rows = [
        extract_features(lot, sale_date)
        for lot, sale_date in zip(lots.to_dict("records"), labeled["SALE DATE"], strict=True)
    ]
    if any(row["zip_code"] is None for row in rows):
        raise ValueError("Labeled development sale has a missing or invalid PLUTO ZIP")
    return rows


def write_development_csv(path, labeled, feature_rows):
    """Publish only the split date, approved features, and target."""
    write_labeled_csv(path, labeled, feature_rows, end=DEVELOPMENT_END)


def write_labeled_csv(path, labeled, feature_rows, *, end):
    sale_dates = pd.to_datetime(labeled["SALE DATE"]).dt.date
    if not sale_dates.between(DEVELOPMENT_START, end, inclusive="left").all():
        raise ValueError("Export contains a sale outside its approved date window")
    if not labeled["target"].isin([0, 1]).all():
        raise ValueError("Development export requires a binary target on every row")

    dataset = pd.DataFrame(feature_rows, columns=FEATURE_NAMES).astype({
        "building_age": "Int64",
        "building_type": "string",
        "zip_code": "string",
        "residential_unit_count": "Int64",
        "building_floor_area": "Float64",
        "lot_area": "Float64",
    })
    dataset.insert(0, "sale_date", sale_dates.to_numpy())
    dataset["target"] = labeled["target"].to_numpy(dtype="int64")

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        dataset.to_csv(temporary_path, index=False, encoding="utf-8", lineterminator="\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    history, candidates = load_development_sales()
    audited = label_sales(history, candidates)
    labeled = audited.dropna(subset="target")
    print(f"\nEligible development sales: {len(audited):,}")
    print(f"Skipped with fewer than 20 comparisons: {len(audited) - len(labeled):,}")
    print(f"Labeled rows: {len(labeled):,}")
    for target in (0, 1):
        count = int(labeled["target"].eq(target).sum())
        share = f"{count / len(labeled):.2%}" if len(labeled) else "n/a"
        print(f"Class {target}: {count:,} ({share})")
    prices = pd.to_numeric(labeled["SALE PRICE"], errors="raise")
    ties = prices.eq(labeled["comparison_median"]) & labeled["target"].eq(0)
    print(f"Median ties assigned to class 0: {ties.sum():,}")

    feature_rows = build_feature_rows(labeled)
    print(f"\nFeature rows: {len(feature_rows):,}")
    for name in FEATURE_NAMES:
        values = [row[name] for row in feature_rows]
        missing = sum(value is None for value in values)
        distinct = len({value for value in values if value is not None})
        types = ", ".join(sorted({type(value).__name__ for value in values if value is not None}))
        print(f"{name}: {missing:,} missing, {distinct:,} distinct, type {types}")
    a8_rows = [row for row in feature_rows if row["building_type"] == "A8"]
    masked_fields = ("residential_unit_count", "building_floor_area", "lot_area")
    if any(row[name] is not None for row in a8_rows for name in masked_fields):
        raise ValueError("A8 shared measurements must be missing")
    print(f"A8 rows with shared measurements masked: {len(a8_rows):,}")
    write_development_csv(DEVELOPMENT_CSV, labeled, feature_rows)
    print(f"Wrote {DEVELOPMENT_CSV.relative_to(RAW_DATA.parent.parent).as_posix()}")


if __name__ == "__main__":
    main()
