"""Batch scoring used by the demo app: file reading, validation and scoring."""
import io
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.scoring import (CustomerFileError, format_probability, read_customer_file, score_customers,
                         validate_customers)
SAMPLE_CSV = Path(__file__).resolve().parents[1] / "app" / "sample_customers.csv"
N_SAMPLE = 25


def _csv_bytes(df: pd.DataFrame, sep=",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode()


# --------------------------------------------------------------- reading ----
def test_reads_the_sample_file():
    df = read_customer_file("sample_customers.csv", SAMPLE_CSV.read_bytes())
    assert len(df) == N_SAMPLE and "customer_ref" in df.columns


def test_reads_semicolon_csv_and_excel(sample_customers):
    semi = read_customer_file("list.csv", _csv_bytes(sample_customers, sep=";"))
    assert list(semi.columns) == list(sample_customers.columns)
    buf = io.BytesIO()
    sample_customers.to_excel(buf, index=False)
    xlsx = read_customer_file("list.xlsx", buf.getvalue())
    assert len(xlsx) == N_SAMPLE


def test_reads_non_utf8_text():
    data = "customer_ref,Contract\nCAFÉ-1,Two year\n".encode("cp1252")
    assert read_customer_file("x.csv", data)["customer_ref"][0] == "CAFÉ-1"


@pytest.mark.parametrize("name, data, message", [
    ("x.csv", b"", "empty"),
    ("x.csv", b"a,b\n", "no customer rows"),
    ("x.txt", b"a,b\n1,2\n", ".csv or .xlsx"),
    ("x.xls", b"a,b\n1,2\n", ".csv or .xlsx"),
    ("x.xlsx", b"this is not an excel file", "could not be read"),
    ("x.csv", b"Contract,Contract\nTwo year,One year\n", "more than once"),
])
def test_bad_files_give_friendly_errors(name, data, message):
    with pytest.raises(CustomerFileError, match=message):
        read_customer_file(name, data)


def test_row_limit():
    with pytest.raises(CustomerFileError, match="at most"):
        read_customer_file("x.csv", b"a\n" + b"1\n" * 11, max_rows=10)


# ------------------------------------------------------------ validation ----
def _as_text(df):
    return df.astype(str)


def test_sample_file_validates_cleanly(model, sample_customers):
    check = validate_customers(_as_text(sample_customers), model.feature_options)
    assert check.ok and not check.warnings, check.warnings
    assert check.data["Tenure Months"].dtype.kind in "if"


def test_case_and_spacing_differences_are_accepted(model, sample_customers):
    df = _as_text(sample_customers).rename(columns={"Tenure Months": "tenure_months"})
    df["Contract"] = df["Contract"].str.upper() + "  "
    check = validate_customers(df, model.feature_options)
    assert check.ok
    assert set(check.data["Contract"]) <= set(model.feature_options["Contract"])


def test_two_columns_mapping_to_one_name_is_an_error(model, sample_customers):
    df = _as_text(sample_customers)
    df["tenure_months"] = df["Tenure Months"]
    check = validate_customers(df, model.feature_options)
    assert not check.ok and "more than once" in check.errors[0]


def test_missing_column_is_an_error(model, sample_customers):
    check = validate_customers(_as_text(sample_customers.drop(columns=["Contract"])), model.feature_options)
    assert not check.ok and "Contract" in check.errors[0] and check.data is None


def test_optional_columns_may_be_missing(model, sample_customers):
    df = _as_text(sample_customers.drop(columns=["Monthly Charges", "Gender", "Senior Citizen"]))
    check = validate_customers(df, model.feature_options)
    assert check.ok and not check.warnings
    assert "Monthly Charges" not in check.data.columns


def test_unknown_category_and_bad_numbers_name_the_rows(model, sample_customers):
    df = _as_text(sample_customers)
    df.loc[2, "Contract"] = "Weekly"
    df.loc[4, "Total Charges"] = "abc"
    df.loc[5, "Tenure Months"] = "inf"
    check = validate_customers(df, model.feature_options)
    assert not check.ok
    joined = " ".join(check.errors)
    assert "Weekly" in joined and "row 4" in joined     # data row 2 = spreadsheet row 4
    assert "Total Charges" in joined and "row 6" in joined
    assert "Tenure Months" in joined and "row 7" in joined


def test_blank_total_only_for_new_customers(model, sample_customers):
    df = _as_text(sample_customers)
    df.loc[0, "Tenure Months"] = "0"
    df.loc[0, "Total Charges"] = ""
    check = validate_customers(df, model.feature_options)
    assert check.ok and check.data.iloc[0]["Total Charges"] == 0.0
    df.loc[1, "Total Charges"] = ""                      # tenure 60: not allowed
    check = validate_customers(df, model.feature_options)
    assert not check.ok and "row 3" in check.errors[0]


def test_out_of_range_and_inconsistent_rows_are_warnings(model, sample_customers):
    df = _as_text(sample_customers)
    df.loc[1, "Tenure Months"] = "120"
    df.loc[0, "Internet Service"] = "No"       # but add-ons still say Yes/No
    check = validate_customers(df, model.feature_options)
    assert check.ok
    assert any("training range" in w for w in check.warnings)
    assert any("Internet Service" in w for w in check.warnings)


# --------------------------------------------------------------- scoring ----
def test_score_customers_orders_and_keeps_reference(model, sample_customers):
    check = validate_customers(_as_text(sample_customers), model.feature_options)
    scored = score_customers(model, check.data)
    assert list(scored.columns[:3]) == ["customer_ref", "churn_probability", "risk_label"]
    assert scored["churn_probability"].is_monotonic_decreasing
    assert set(scored["risk_label"]) <= {"High", "Medium", "Low"}
    assert len(scored) == N_SAMPLE and "Monthly Charges" in scored.columns


@pytest.mark.parametrize("p, text", [(0.003, "<1%"), (0.0099, "<1%"), (0.01, "1%"), (0.613, "61%"),
                                     (0.99, "99%"), (0.996, ">99%")])
def test_format_probability(p, text):
    assert format_probability(p) == text
