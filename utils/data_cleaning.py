"""
data_cleaning.py

Cleans the raw churn export (churn_raw.csv) into a well-typed DataFrame.

The raw file has several known data-quality problems:
    - signup_date / last_login_date use 5+ inconsistent date formats
    - auto_renew is a string with 10 different spellings of true/false
    - nps_score uses '-' (em dash) instead of a real null for ~19% of rows
    - company_name has stray trailing whitespace
    - last_login_date is blank for accounts that rarely/never logged in

Every function here is deterministic and side-effect free, so it can be
reused by both the training notebook and the live Streamlit app without
risking the two falling out of sync.
"""

import pandas as pd
import numpy as np

# Snapshot date the whole dataset was exported on. Used to compute
# recency / age features. Hard-coded because it's a fixed property of
# this dataset, not something derived at runtime.
OBSERVATION_DATE = pd.Timestamp("2025-01-15")

# auto_renew arrives as free-text; this is every variant seen in the
# raw file mapped to a real boolean.
_AUTO_RENEW_MAP = {
    "y": True, "yes": True, "true": True, "1": True,
    "n": False, "no": False, "false": False, "0": False,
}


def parse_mixed_date(series: pd.Series) -> pd.Series:
    """
    Parse a column that contains a mix of date formats into datetime64.

    Formats observed in this dataset:
        2023-04-25              (ISO)
        07/05/2024               (day-first slash — see note below)
        Apr 21, 2023              (Month DD, YYYY)
        03-Nov-2024               (DD-Mon-YYYY)
        2023-03-09 22:31:36        (ISO with time)

    Note on the slash format: it's ambiguous in isolation (could be
    DD/MM or MM/DD), but other rows in the same column contain values
    like '15/01/2023' where 15 cannot be a month. That means this
    column is day-first throughout, so we parse with dayfirst=True.
    This is an explicit assumption — documented here and in REPORT.md.
    """
    return pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce")


def clean_auto_renew(series: pd.Series) -> pd.Series:
    """Map auto_renew's 10 string variants (Y/N/Yes/No/true/false/TRUE/
    FALSE/1/0) to a proper boolean. Unrecognized values become NaN
    rather than being silently guessed."""
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map(_AUTO_RENEW_MAP)


def clean_nps_score(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Convert nps_score's '-' (em dash, meaning 'no survey response') into
    a real NaN, and return a companion boolean flag marking which rows
    were missing. The flag matters because "customer didn't bother
    responding to an NPS survey" is itself a signal, and collapsing it
    into an imputed number would throw that away.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    missing_flag = numeric.isna()
    return numeric, missing_flag


def clean_company_name(series: pd.Series) -> pd.Series:
    """Strip stray leading/trailing whitespace from company names."""
    return series.str.strip()


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """
    Load churn_raw.csv and return a fully cleaned DataFrame.

    This is the single entry point both the notebook and the Streamlit
    app should call — nothing downstream should re-implement cleaning
    logic. Column types after this function:

        signup_date, last_login_date  -> datetime64 (NaT allowed for
                                          last_login_date)
        auto_renew                    -> bool (nullable)
        nps_score                     -> float (NaN allowed)
        nps_missing                   -> bool  (new)
        never_logged_in               -> bool  (new)
        company_name                  -> str, whitespace-stripped
        everything else               -> unchanged
    """
    df = pd.read_csv(csv_path)

    df["company_name"] = clean_company_name(df["company_name"])

    df["signup_date"] = parse_mixed_date(df["signup_date"])
    df["last_login_date"] = parse_mixed_date(df["last_login_date"])
    df["never_logged_in"] = df["last_login_date"].isna()

    df["auto_renew"] = clean_auto_renew(df["auto_renew"])

    df["nps_score"], df["nps_missing"] = clean_nps_score(df["nps_score"])

    return df


if __name__ == "__main__":
    # Quick manual smoke test against the real file.
    cleaned = load_and_clean("data/churn_raw.csv")
    print(cleaned.dtypes)
    print()
    print("Rows:", len(cleaned))
    print("signup_date parse failures (NaT):", cleaned["signup_date"].isna().sum())
    print("never_logged_in:", cleaned["never_logged_in"].sum())
    print("nps_missing:", cleaned["nps_missing"].sum())
    print("auto_renew nulls after mapping:", cleaned["auto_renew"].isna().sum())
    print(cleaned[["company_name", "signup_date", "last_login_date",
                    "auto_renew", "nps_score", "nps_missing"]].head())
