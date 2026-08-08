import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from pd_model_project.config import (
    BAD_STATUSES,
    DEFAULT_SAMPLE_SIZE,
    ENGINEERED_FEATURES,
    FINAL_OUTCOME_STATUSES,
    GOOD_STATUSES,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    LOCAL_MPLCONFIGDIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    STARTER_FEATURES,
    TABLES_DIR,
    TEXT_COLUMNS,
    TOTAL_ROWS_ESTIMATE,
)


def set_plot_environment() -> None:
    """Tell Matplotlib to store its cache inside the project area."""
    os.environ["MPLCONFIGDIR"] = str(LOCAL_MPLCONFIGDIR)


def get_dataset_size_gb(path: Path = RAW_DATA_PATH) -> float:
    """Return the raw dataset size in gigabytes for reporting."""
    return path.stat().st_size / (1024 ** 3)


def read_preview(nrows: int = 5, path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load only a few rows to inspect columns and file structure safely."""
    return pd.read_csv(path, nrows=nrows, low_memory=False)


def load_dataset(
    use_full_data: bool = False,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    path: Path = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Load either the full file or a smaller starter sample for fast work."""
    if use_full_data:
        return pd.read_csv(path, low_memory=False)

    # Simple and readable approach: start from the top of the file for the first pass.
    return pd.read_csv(path, nrows=sample_size, low_memory=False)


def load_portfolio_sample(
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    path: Path = RAW_DATA_PATH,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Build a sample spread across the whole file instead of only the first rows."""
    sampled_chunks = []
    sampled_rows = 0
    random_seed = RANDOM_STATE

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        # Take a chunk-sized share of the final sample target.
        target_from_chunk = max(1, round(sample_size * len(chunk) / TOTAL_ROWS_ESTIMATE))
        target_from_chunk = min(target_from_chunk, len(chunk))

        sampled_chunk = chunk.sample(n=target_from_chunk, random_state=random_seed)
        sampled_chunks.append(sampled_chunk)
        sampled_rows += len(sampled_chunk)
        random_seed += 1

    sampled_df = pd.concat(sampled_chunks, ignore_index=True)

    # Trim or top up slightly so the final sample size is stable.
    if len(sampled_df) > sample_size:
        sampled_df = sampled_df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)
    else:
        sampled_df = sampled_df.reset_index(drop=True)

    return sampled_df


def get_full_loan_status_counts(
    path: Path = RAW_DATA_PATH,
    chunksize: int = 300_000,
) -> pd.DataFrame:
    """Count loan statuses on the full file without loading all columns into memory."""
    counts: dict[object, int] = {}

    for chunk in pd.read_csv(path, usecols=["loan_status"], chunksize=chunksize):
        value_counts = chunk["loan_status"].value_counts(dropna=False)
        for status, count in value_counts.items():
            counts[status] = counts.get(status, 0) + int(count)

    counts_df = pd.DataFrame(
        {"loan_status": list(counts.keys()), "count": list(counts.values())}
    ).sort_values("count", ascending=False)

    return counts_df.reset_index(drop=True)


def map_target(loan_status: object) -> float:
    """Map raw loan status into a simple binary default target."""
    if pd.isna(loan_status):
        return np.nan
    if loan_status in GOOD_STATUSES:
        return 0.0
    if loan_status in BAD_STATUSES:
        return 1.0
    return np.nan


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the binary target column called target_default."""
    df = df.copy()
    df["target_default"] = df["loan_status"].map(map_target)
    return df


def keep_final_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows where the loan reached a final good or bad outcome."""
    return df[df["loan_status"].isin(FINAL_OUTCOME_STATUSES)].copy()


def clean_numeric_text(series: pd.Series) -> pd.Series:
    """Convert text-like numeric fields such as percentages into real numbers."""
    text = series.astype(str).str.replace("%", "", regex=False)
    text = text.str.replace("$", "", regex=False)
    text = text.str.replace(",", "", regex=False)
    text = text.str.strip()
    return pd.to_numeric(text, errors="coerce")


def prepare_basic_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Create a beginner-friendly cleaned table for EDA and baseline modeling."""
    df = df.copy()

    # These columns are often needed early in EDA and baseline modeling.
    numeric_columns = [
        "loan_amnt",
        "int_rate",
        "installment",
        "annual_inc",
        "dti",
        "fico_range_low",
        "fico_range_high",
        "inq_last_6mths",
        "delinq_2yrs",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "mort_acc",
        "pub_rec_bankruptcies",
        "tax_liens",
        "tot_cur_bal",
        "tot_coll_amt",
        "total_rev_hi_lim",
        "acc_open_past_24mths",
        "bc_util",
        "bc_open_to_buy",
    ]

    # Convert key numeric-looking columns from text to numbers.
    for column in numeric_columns:
        if column in df.columns:
            df[column] = clean_numeric_text(df[column])

    # Convert core date columns so we can create vintage and history features.
    if "issue_d" in df.columns:
        df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    if "earliest_cr_line" in df.columns:
        df["earliest_cr_line"] = pd.to_datetime(
            df["earliest_cr_line"],
            format="%b-%Y",
            errors="coerce",
        )

    # Create a few simple helper features that are easy to explain in notebooks.
    if "term" in df.columns:
        df["term_months"] = pd.to_numeric(
            df["term"].astype(str).str.extract(r"(\d+)")[0],
            errors="coerce",
        )
    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_average"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    if {"annual_inc", "loan_amnt"}.issubset(df.columns):
        df["income_to_loan_ratio"] = df["annual_inc"] / df["loan_amnt"].replace(0, np.nan)
    if {"installment", "annual_inc"}.issubset(df.columns):
        monthly_income = df["annual_inc"] / 12
        df["installment_to_income"] = df["installment"] / monthly_income.replace(0, np.nan)
    if {"revol_bal", "annual_inc"}.issubset(df.columns):
        df["revol_bal_to_income"] = df["revol_bal"] / df["annual_inc"].replace(0, np.nan)
    if {"issue_d", "earliest_cr_line"}.issubset(df.columns):
        months = (df["issue_d"] - df["earliest_cr_line"]) / np.timedelta64(1, "D")
        df["credit_history_length_years"] = months / 365.25
    if "issue_d" in df.columns:
        df["issue_year"] = df["issue_d"].dt.year
    if "delinq_2yrs" in df.columns:
        df["delinq_flag"] = (df["delinq_2yrs"].fillna(0) > 0).astype(int)
    if "inq_last_6mths" in df.columns:
        df["recent_inquiry_flag"] = (df["inq_last_6mths"].fillna(0) >= 2).astype(int)
    if "revol_util" in df.columns:
        df["high_revol_util_flag"] = (df["revol_util"].fillna(0) >= 70).astype(int)
    if "pub_rec_bankruptcies" in df.columns:
        df["bankruptcy_flag"] = (df["pub_rec_bankruptcies"].fillna(0) > 0).astype(int)
    if "mort_acc" in df.columns:
        df["mortgage_account_flag"] = (df["mort_acc"].fillna(0) > 0).astype(int)

    # Replace infinite values if a ratio created them.
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_columns:
        df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)

    return df


def get_exclusion_columns(df: pd.DataFrame) -> list[str]:
    """Return columns that should not go into an origination-time PD model."""
    columns = set(df.columns)
    excluded = [
        column
        for column in LEAKAGE_COLUMNS + ID_COLUMNS + TEXT_COLUMNS
        if column in columns
    ]
    return sorted(set(excluded))


def build_modeling_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Create the starter modeling table used by later notebooks."""
    # Step 1. Build the binary target.
    df = add_target(df)

    # Step 2. Keep only completed outcomes.
    df = keep_final_outcomes(df)

    # Step 3. Clean and enrich basic fields.
    df = prepare_basic_fields(df)

    # Step 4. Keep a small, readable feature set for the first baseline.
    selected_columns = [column for column in STARTER_FEATURES if column in df.columns]
    extra_columns = [
        "target_default",
        *ENGINEERED_FEATURES,
    ]
    all_columns = selected_columns + [column for column in extra_columns if column in df.columns]
    df = df[all_columns].copy()

    return df


def _prepare_binned_feature(series: pd.Series, n_bins: int = 5) -> pd.Series:
    """Turn a raw feature into bins suitable for simple WoE / IV calculation."""
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if non_null.nunique() <= 1:
            return pd.Series(["single_value"] * len(series), index=series.index)
        try:
            return pd.qcut(series, q=n_bins, duplicates="drop").astype(str)
        except Exception:
            return series.round(4).astype(str)

    return series.fillna("Missing").astype(str)


def calculate_woe_iv_table(
    df: pd.DataFrame,
    feature: str,
    target: str = "target_default",
    n_bins: int = 5,
) -> pd.DataFrame:
    """Create a simple WoE / IV table for one feature using coarse bins."""
    working_df = df[[feature, target]].dropna(subset=[target]).copy()
    working_df["feature_bin"] = _prepare_binned_feature(working_df[feature], n_bins=n_bins)

    summary = (
        working_df.groupby("feature_bin", dropna=False)[target]
        .agg(total_count="size", bad_count="sum")
        .reset_index()
    )
    summary["good_count"] = summary["total_count"] - summary["bad_count"]

    total_good = summary["good_count"].sum()
    total_bad = summary["bad_count"].sum()

    summary["good_dist"] = (summary["good_count"] + 0.5) / (total_good + 0.5 * len(summary))
    summary["bad_dist"] = (summary["bad_count"] + 0.5) / (total_bad + 0.5 * len(summary))
    summary["woe"] = np.log(summary["good_dist"] / summary["bad_dist"])
    summary["iv_component"] = (summary["good_dist"] - summary["bad_dist"]) * summary["woe"]
    summary["feature"] = feature

    return summary[
        [
            "feature",
            "feature_bin",
            "total_count",
            "good_count",
            "bad_count",
            "good_dist",
            "bad_dist",
            "woe",
            "iv_component",
        ]
    ]


def calculate_iv_summary(
    df: pd.DataFrame,
    features: list[str],
    target: str = "target_default",
    n_bins: int = 5,
) -> pd.DataFrame:
    """Calculate a simple IV ranking for a list of candidate features."""
    rows = []

    for feature in features:
        if feature not in df.columns or feature == target:
            continue

        try:
            woe_table = calculate_woe_iv_table(df, feature=feature, target=target, n_bins=n_bins)
            rows.append(
                {
                    "feature": feature,
                    "information_value": float(woe_table["iv_component"].sum()),
                    "non_null_rows": int(df[feature].notna().sum()),
                    "n_unique": int(df[feature].nunique(dropna=True)),
                }
            )
        except Exception:
            continue

    iv_df = pd.DataFrame(rows).sort_values("information_value", ascending=False)
    return iv_df.reset_index(drop=True)


def save_json(data: dict, output_path: Path) -> None:
    """Save a small dictionary as a JSON file."""
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    """Save a pandas DataFrame as CSV without the index."""
    df.to_csv(output_path, index=False)


def create_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Build a simple data dictionary for documentation and review."""
    dictionary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
            "missing_rate": [df[column].isna().mean() for column in df.columns],
            "n_unique": [df[column].nunique(dropna=True) for column in df.columns],
        }
    )
    return dictionary.sort_values(["missing_rate", "column"], ascending=[False, True])


def write_project_summary_file() -> None:
    """Save a small project summary with basic dataset facts."""
    summary = {
        "dataset_path": str(RAW_DATA_PATH),
        "dataset_size_gb": round(get_dataset_size_gb(), 3),
        "recommended_initial_sample_size": DEFAULT_SAMPLE_SIZE,
        "reason_for_sample": "Fast and readable first-pass EDA on a large file.",
    }
    save_json(summary, TABLES_DIR / "project_summary.json")
