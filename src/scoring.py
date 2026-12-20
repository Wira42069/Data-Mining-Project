"""
Putting the model to use (KDD stage 5): everything the demo app does with a customer
list, kept out of the Streamlit file so it can be unit-tested (tests/test_scoring.py).

read_customer_file()   parse an uploaded CSV / Excel file, with clear error messages
validate_customers()   check columns, categories and numbers against the training data
score_customers()      calibrated churn probability and risk label, riskiest first
format_probability()   probability as text for the screen
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

from . import config

MAX_ROWS = 50_000
INTERNET_ADDONS = config.INTERNET_ADDONS
# Attributes the model does not use but a file may contain; they are checked and kept in
# the output, never used for scoring.
OPTIONAL_COLUMNS = config.COLLINEAR_EXCLUDED_FEATURES + config.SENSITIVE_FEATURES


class CustomerFileError(ValueError):
    """The uploaded file cannot be read; the message is shown to the user as is."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CustomerFileError("The file's text encoding could not be read. Save it as UTF-8 CSV and try again.")


def read_customer_file(name: str, data: bytes, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """
    Read an uploaded .csv or .xlsx file into a DataFrame of strings.

    Values are read as text so nothing is silently converted; validate_customers()
    does the checking. Comma- and semicolon-separated CSV files are both accepted
    (Excel saves CSV with semicolons in some regional settings).
    """
    if not data:
        raise CustomerFileError("The file is empty.")
    suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if suffix not in ("csv", "xlsx"):
        raise CustomerFileError("Please upload a .csv or .xlsx file.")
    try:
        if suffix == "csv":
            df = pd.read_csv(io.StringIO(_decode(data)), sep=None, engine="python", dtype=str)
        else:
            df = pd.read_excel(io.BytesIO(data), dtype=str)
    except CustomerFileError:
        raise
    except pd.errors.EmptyDataError:
        raise CustomerFileError("The file has no columns or rows.") from None
    except Exception as err:  # malformed CSV, corrupt or password-protected Excel file, ...
        raise CustomerFileError(f"The file could not be read ({type(err).__name__}). "
                                "Check that it is a valid CSV or Excel file.") from None
    df.columns = [str(c).strip() for c in df.columns]
    # pandas renames a repeated header "Contract" to "Contract.1"; report it instead.
    repeated = sorted({m.group(1) for c in df.columns if (m := re.fullmatch(r"(.+)\.\d+", c))
                       and m.group(1) in df.columns})
    if repeated:
        raise CustomerFileError(f"Column(s) appear more than once: {', '.join(repeated)}.")
    df = df.dropna(how="all")
    if df.empty:
        raise CustomerFileError("The file has a header but no customer rows.")
    if len(df) > max_rows:
        raise CustomerFileError(f"The file has {len(df):,} rows; the demo accepts at most {max_rows:,}.")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class ValidationResult:
    data: pd.DataFrame | None                 # cleaned rows, ready to score (None if there are errors)
    errors: list[str] = field(default_factory=list)    # the file must be fixed
    warnings: list[str] = field(default_factory=list)  # scored anyway, but worth knowing

    @property
    def ok(self) -> bool:
        return not self.errors


def _key(text: str) -> str:
    return re.sub(r"[\s_]+", " ", str(text)).strip().lower()


def _rows(mask: pd.Series) -> str:
    """'rows 2, 5 and 9' using spreadsheet row numbers (header = row 1)."""
    rows = [str(i + 2) for i in np.flatnonzero(np.asarray(mask))]
    shown = rows[:5] + (["..."] if len(rows) > 5 else [])
    return f"row{'s' if len(rows) > 1 else ''} {', '.join(shown)}"


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def validate_customers(df: pd.DataFrame, options: Mapping[str, object]) -> ValidationResult:
    """
    Check an uploaded list against the categories and ranges the model saw in training.

    `options` is ChurnRiskModel.feature_options: the allowed levels of every categorical
    attribute and min / max / median of every numeric one. Column names and category
    values are matched ignoring case, extra spaces and underscores ("tenure_months", "yes").
    The 16 model attributes are required; Monthly Charges, Gender and Senior Citizen are
    optional. Total Charges may be blank only for a new customer (tenure 0), as in the
    training data, and is then 0.
    """
    errors, warnings = [], []
    out = df.copy()

    # Column names: accept case / space / underscore differences.
    known = config.FEATURES + OPTIONAL_COLUMNS
    canonical = {_key(c): c for c in known}
    targets = [canonical.get(_key(c)) for c in out.columns]
    clashes = sorted({t for t in targets if t is not None and targets.count(t) > 1})
    if clashes:
        return ValidationResult(None, [f"Column(s) given more than once (after ignoring case and spaces): "
                                       f"{', '.join(clashes)}."])
    out = out.rename(columns={c: t for c, t in zip(out.columns, targets) if t is not None and c != t})
    missing = [c for c in config.FEATURES if c not in out.columns]
    if missing:
        return ValidationResult(None, [f"Missing column(s): {', '.join(missing)}."])

    # Categorical attributes: values must be levels seen in training.
    categorical = config.CATEGORICAL_FEATURES + [c for c in config.SENSITIVE_FEATURES if c in out.columns]
    for col in categorical:
        allowed = {_key(v): v for v in options[col]}
        raw = out[col].fillna("").astype(str).str.strip()
        mapped = raw.map(lambda v: allowed.get(_key(v)))
        bad = mapped.isna()
        if col in config.SENSITIVE_FEATURES:
            bad &= raw != ""          # optional extras may be blank
        if bad.any():
            values = ", ".join(sorted(set(raw[bad]))[:5]) or "(blank)"
            errors.append(f"**{col}**: unknown value(s) {values} in {_rows(bad)}; "
                          f"allowed: {', '.join(options[col])}.")
        out[col] = mapped

    # Numeric attributes: finite numbers of 0 or more.
    def number(col: str, allow_blank: bool) -> pd.Series:
        text = out[col] if col in out.columns else pd.Series([None] * len(out), index=out.index)
        blank = _blank(text)
        values = pd.to_numeric(text, errors="coerce")
        bad = (~blank & (values.isna() | ~np.isfinite(values.fillna(0)) | (values < 0)))
        if not allow_blank:
            bad |= blank
        if bad.any():
            errors.append(f"**{col}**: needs a number of 0 or more{' (or an empty cell)' if allow_blank else ''} "
                          f"in {_rows(bad)}.")
        return values.where(~blank)

    tenure = number("Tenure Months", allow_blank=False)
    total = number("Total Charges", allow_blank=True)
    monthly = number("Monthly Charges", allow_blank=True) if "Monthly Charges" in out.columns else None
    if errors:
        return ValidationResult(None, errors)
    # Same rule as the data cleaning (src/data.py): a blank total means "not billed yet".
    blank_total = total.isna() & (tenure != 0)
    if blank_total.any():
        return ValidationResult(None, [f"**Total Charges**: empty in {_rows(blank_total)}; it may only be "
                                       "empty when Tenure Months is 0."])
    out["Tenure Months"] = tenure
    out["Total Charges"] = total.fillna(0.0)
    if monthly is not None:
        out["Monthly Charges"] = monthly

    # Values outside the training range are scored, but the model is extrapolating there.
    for col in config.NUMERIC_FEATURES:
        rng = options.get(col)
        if isinstance(rng, Mapping):
            outside = (out[col] < rng["min"]) | (out[col] > rng["max"])
            if outside.any():
                warnings.append(f"**{col}** is outside the training range ({rng['min']:g} to {rng['max']:g}) "
                                f"in {_rows(outside)}; treat those scores with care.")

    # Combinations that cannot occur in the training data.
    no_net = out["Internet Service"] == "No"
    clash = no_net & (out[INTERNET_ADDONS] != "No internet service").any(axis=1)
    clash |= ~no_net & (out[INTERNET_ADDONS] == "No internet service").any(axis=1)
    if clash.any():
        warnings.append(f"Internet add-ons do not match Internet Service in {_rows(clash)} "
                        "(use 'No internet service' exactly when Internet Service is No).")
    no_phone = out["Phone Service"] == "No"
    clash = (no_phone != (out["Multiple Lines"] == "No phone service"))
    if clash.any():
        warnings.append(f"Multiple Lines does not match Phone Service in {_rows(clash)} "
                        "(use 'No phone service' exactly when Phone Service is No).")
    return ValidationResult(out, [], warnings)


# ---------------------------------------------------------------------------
# Scoring and decisions
# ---------------------------------------------------------------------------
def score_customers(model, data: pd.DataFrame) -> pd.DataFrame:
    """Add churn_probability and risk_label; riskiest first; extra columns (e.g. a reference) first."""
    features = list(getattr(model, "features", config.FEATURES))
    scored = data.copy()
    scored["churn_probability"] = model.predict_proba(data[features])
    scored["risk_label"] = [model.risk_label(p) for p in scored["churn_probability"]]
    scored = scored.sort_values("churn_probability", ascending=False, kind="stable")
    attributes = [c for c in config.ALL_FEATURES if c in data.columns]
    extra = [c for c in data.columns if c not in attributes]
    return scored[extra + ["churn_probability", "risk_label"] + attributes]


def format_probability(p: float) -> str:
    """Whole percent, but '<1%' / '>99%' at the extremes so a tiny risk never reads as exactly 0%."""
    if p < 0.01:
        return "<1%"
    if p > 0.99:
        return ">99%"
    return f"{p:.0%}"
