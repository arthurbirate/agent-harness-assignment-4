"""Extract the approved features from one PLUTO lot and sale date."""

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from math import isfinite


FEATURE_NAMES = (
    "building_age",
    "building_type",
    "zip_code",
    "residential_unit_count",
    "building_floor_area",
    "lot_area",
)


def _positive_integer(value):
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    if number.is_finite() and number > 0 and number == number.to_integral_value():
        return int(number)
    return None


def _positive_area(value):
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if isfinite(number) and number > 0 else None


def extract_features(pluto_lot, sale_date):
    """Return ordered Python values or None from a PLUTO mapping and a valid date."""
    if isinstance(sale_date, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", sale_date):
        sale_date = date.fromisoformat(sale_date)
    if not isinstance(sale_date, date) or not isinstance(sale_date.year, int):
        raise ValueError("sale_date must be a valid date or YYYY-MM-DD string")

    year_built = _positive_integer(pluto_lot.get("yearbuilt"))
    age = None if year_built is None or year_built > sale_date.year else sale_date.year - year_built
    building_type = str(pluto_lot.get("bldgclass")).strip().upper()
    if not re.fullmatch(r"[A-Z][0-9]", building_type):
        building_type = None
    zip_code = str(pluto_lot.get("zipcode")).strip()
    if not re.fullmatch(r"[0-9]{5}", zip_code) or zip_code == "00000":
        zip_code = None

    units = floor_area = lot_area = None
    if building_type != "A8":
        units = _positive_integer(pluto_lot.get("unitsres"))
        floor_area = _positive_area(pluto_lot.get("bldgarea"))
        lot_area = _positive_area(pluto_lot.get("lotarea"))

    return dict(zip(FEATURE_NAMES, (age, building_type, zip_code, units, floor_area, lot_area), strict=True))
