from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "accepted_2007_to_2018Q4.csv"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"
SRC_DIR = PROJECT_ROOT / "src"

DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"
MODELS_DIR = ARTIFACTS_DIR / "models"

LOCAL_MPLCONFIGDIR = PROJECT_ROOT / ".matplotlib"

RANDOM_STATE = 42
DEFAULT_SAMPLE_SIZE = 200_000
TOTAL_ROWS_ESTIMATE = 2_260_701

GOOD_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}

BAD_STATUSES = {
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
}

FINAL_OUTCOME_STATUSES = GOOD_STATUSES | BAD_STATUSES

LEAKAGE_COLUMNS = [
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "deferral_term",
    "hardship_amount",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "hardship_length",
    "hardship_dpd",
    "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
]

ID_COLUMNS = ["id", "member_id", "url"]
TEXT_COLUMNS = ["emp_title", "desc", "title"]

STARTER_FEATURES = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "purpose",
    "addr_state",
    "dti",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "delinq_2yrs",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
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

ENGINEERED_FEATURES = [
    "term_months",
    "fico_average",
    "income_to_loan_ratio",
    "installment_to_income",
    "revol_bal_to_income",
    "credit_history_length_years",
    "delinq_flag",
    "recent_inquiry_flag",
    "high_revol_util_flag",
    "bankruptcy_flag",
    "mortgage_account_flag",
    "issue_year",
]


def ensure_directories() -> None:
    for path in [
        NOTEBOOKS_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        MODELS_DIR,
        LOCAL_MPLCONFIGDIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
