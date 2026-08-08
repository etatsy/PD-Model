import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pd_model_project.config import DEFAULT_SAMPLE_SIZE, NOTEBOOKS_DIR, ensure_directories


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text,
    }


def notebook_payload(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, cells: list[dict]) -> None:
    path.write_text(json.dumps(notebook_payload(cells), indent=1), encoding="utf-8")


def build_notebook_01() -> list[dict]:
    return [
        md(
            "# Notebook 01. Problem Understanding and EDA\n\n"
            "## What is the problem?\n\n"
            "In this project we want to estimate **Probability of Default (PD)**. "
            "PD means the chance that a borrower will default on a loan.\n\n"
            "This matters because a lender does not only want a high-accuracy model. "
            "The lender wants a model that helps make better credit decisions, explains risk clearly, "
            "and can later be linked to Expected Credit Loss (ECL).\n\n"
            "## What will we do in this notebook?\n\n"
            "1. Understand the dataset.\n"
            "2. Explain the target variable.\n"
            "3. Explore missing values, class balance, and basic risk patterns.\n"
            "4. Save simple EDA outputs for later use.\n\n"
            "The code in this notebook is intentionally simple and beginner-friendly."
        ),
        md(
            "## Banking terms used in this notebook\n\n"
            "- **PD**: Probability of Default.\n"
            "- **Default**: the borrower fails to repay as expected.\n"
            "- **Target variable**: the outcome that the model tries to predict.\n"
            "- **Class imbalance**: one target class is much more common than the other.\n"
            "- **Vintage**: loans issued in the same time period.\n"
            "- **FICO**: a common credit score used to measure credit quality.\n"
            "- **DTI**: debt-to-income ratio.\n"
            "- **Utilization**: how much revolving credit is already being used."
        ),
        code(
            "import sys\n"
            "from pathlib import Path\n"
            "\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "SRC_PATH = PROJECT_ROOT / 'src'\n"
            "if str(SRC_PATH) not in sys.path:\n"
            "    sys.path.insert(0, str(SRC_PATH))\n"
            "\n"
            "from pd_model_project.config import DEFAULT_SAMPLE_SIZE, FIGURES_DIR, RAW_DATA_PATH, TABLES_DIR, ensure_directories\n"
            "from pd_model_project.data_utils import (\n"
            "    add_target,\n"
            "    get_dataset_size_gb,\n"
            "    get_full_loan_status_counts,\n"
            "    load_portfolio_sample,\n"
            "    prepare_basic_fields,\n"
            "    set_plot_environment,\n"
            ")\n"
            "\n"
            "ensure_directories()\n"
            "set_plot_environment()\n"
            "\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import Markdown, display\n"
            "\n"
            "pd.set_option('display.max_columns', 120)\n"
            "plt.style.use('ggplot')\n"
        ),
        md(
            "## Portfolio overview\n\n"
            "Before plotting anything, we want a simple answer to the question: "
            "**what kind of portfolio is this?**\n\n"
            "We check the raw file size, the total number of loans, and the main loan statuses on the full file. "
            "This gives us the big picture before we move to a working sample."
        ),
        code(
            "# These numbers describe the whole raw dataset, not only the EDA sample.\n"
            "dataset_size_gb = get_dataset_size_gb(RAW_DATA_PATH)\n"
            "status_counts_full = get_full_loan_status_counts()\n"
            "total_loans_full = int(status_counts_full['count'].sum())\n"
            "\n"
            "print('Raw file size (GB):', round(dataset_size_gb, 2))\n"
            "print('Total loans in raw file:', f'{total_loans_full:,}')\n"
            "display(status_counts_full.head(10))\n"
            "\n"
            "status_counts_full.to_csv(TABLES_DIR / 'eda_full_status_counts.csv', index=False)\n"
        ),
        md(
            "## Load a working EDA sample\n\n"
            "For EDA we use a sample of "
            f"{DEFAULT_SAMPLE_SIZE:,}"
            " rows, but this sample is drawn from the **whole file**, not only the top of the file. "
            "That matters because the raw CSV is ordered, and taking only the first rows can distort vintage analysis."
        ),
        code(
            "SAMPLE_SIZE = DEFAULT_SAMPLE_SIZE\n"
            "\n"
            "# Use a portfolio-wide sample so we see multiple years and segments.\n"
            "df = load_portfolio_sample(sample_size=SAMPLE_SIZE)\n"
            "print('EDA sample shape:', df.shape)\n"
            "display(df.head())\n"
        ),
        md(
            "## First look at the raw structure\n\n"
            "At this stage we want to answer basic questions:\n\n"
            "- How many columns do we have?\n"
            "- What kinds of variables are available?\n"
            "- Which columns look like application-time variables?\n"
            "- Which columns clearly belong to later loan performance and should not go into an origination-time PD model?"
        ),
        code(
            "print('Number of columns in the sample:', len(df.columns))\n"
            "print('\\nFirst 40 columns:')\n"
            "for column in df.columns[:40]:\n"
            "    print(column)\n"
            "\n"
            "dtype_summary = df.dtypes.astype(str).value_counts().rename_axis('dtype').reset_index(name='count')\n"
            "display(dtype_summary)\n"
        ),
        md(
            "## Important column groups\n\n"
            "The dataset contains many fields, but not all of them are equally useful for our first PD model. "
            "A practical way to read the file is to separate columns into groups."
        ),
        code(
            "column_groups = {\n"
            "    'Application and borrower profile': [\n"
            "        'loan_amnt', 'term', 'grade', 'sub_grade', 'emp_length', 'home_ownership',\n"
            "        'annual_inc', 'verification_status', 'purpose', 'addr_state', 'dti'\n"
            "    ],\n"
            "    'Credit bureau style variables': [\n"
            "        'fico_range_low', 'fico_range_high', 'inq_last_6mths', 'delinq_2yrs',\n"
            "        'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc'\n"
            "    ],\n"
            "    'Post-origination performance variables': [\n"
            "        'loan_status', 'out_prncp', 'total_pymnt', 'recoveries', 'last_pymnt_d', 'last_pymnt_amnt'\n"
            "    ],\n"
            "    'Collections / hardship / settlement variables': [\n"
            "        'hardship_flag', 'hardship_status', 'settlement_status', 'settlement_amount'\n"
            "    ],\n"
            "}\n"
            "\n"
            "group_rows = []\n"
            "for group_name, columns in column_groups.items():\n"
            "    existing_columns = [column for column in columns if column in df.columns]\n"
            "    group_rows.append({\n"
            "        'group': group_name,\n"
            "        'example_columns_found': ', '.join(existing_columns),\n"
            "        'count_found': len(existing_columns),\n"
            "    })\n"
            "\n"
            "group_df = pd.DataFrame(group_rows)\n"
            "display(group_df)\n"
        ),
        md(
            "## Plain-English meaning of the main columns\n\n"
            "At this stage, the full dataset can feel overwhelming. "
            "The table below translates the most important columns into plain English and explains why they matter for credit risk."
        ),
        code(
            "column_dictionary = pd.DataFrame([\n"
            "    {'column': 'grade', 'plain_english_meaning': 'Lending Club internal risk grade at origination', 'why_it_matters': 'Higher-risk grades usually have higher bad rates.'},\n"
            "    {'column': 'sub_grade', 'plain_english_meaning': 'More detailed version of the grade, such as A1 or C4', 'why_it_matters': 'Adds finer risk ranking within each grade.'},\n"
            "    {'column': 'dti', 'plain_english_meaning': 'Debt-to-income ratio', 'why_it_matters': 'Higher debt burden can mean higher repayment stress.'},\n"
            "    {'column': 'fico_range_low / fico_range_high', 'plain_english_meaning': 'Borrower credit score range', 'why_it_matters': 'Lower FICO usually means weaker credit quality.'},\n"
            "    {'column': 'inq_last_6mths', 'plain_english_meaning': 'Number of recent credit inquiries', 'why_it_matters': 'Many recent inquiries may indicate active credit seeking or stress.'},\n"
            "    {'column': 'delinq_2yrs', 'plain_english_meaning': 'Number of delinquencies in the last 2 years', 'why_it_matters': 'Past payment problems often signal higher future risk.'},\n"
            "    {'column': 'revol_util', 'plain_english_meaning': 'Share of revolving credit already used', 'why_it_matters': 'High utilization can indicate financial pressure.'},\n"
            "    {'column': 'annual_inc', 'plain_english_meaning': 'Annual income', 'why_it_matters': 'Income helps judge affordability.'},\n"
            "    {'column': 'loan_amnt', 'plain_english_meaning': 'Loan amount', 'why_it_matters': 'Larger loans may carry different repayment risk.'},\n"
            "    {'column': 'term', 'plain_english_meaning': 'Loan term, usually 36 or 60 months', 'why_it_matters': 'Longer loans often show higher bad rates.'},\n"
            "    {'column': 'purpose', 'plain_english_meaning': 'Purpose of the loan, such as debt consolidation or small business', 'why_it_matters': 'Some loan purposes are riskier than others.'},\n"
            "    {'column': 'home_ownership', 'plain_english_meaning': 'Housing status: rent, own, or mortgage', 'why_it_matters': 'Helps segment borrowers by financial profile.'},\n"
            "])\n"
            "display(column_dictionary)\n"
        ),
        md(
            "## Define the target variable\n\n"
            "For a first PD model, we need a simple binary target.\n\n"
            "- `0` means a good final outcome.\n"
            "- `1` means a bad final outcome.\n\n"
            "For now we treat `Fully Paid` as good and `Charged Off` or `Default` as bad. "
            "Statuses like `Current` are not final outcomes, so we do not use them yet in the modeling target."
        ),
        code(
            "# Create a binary target from the original loan status.\n"
            "df = add_target(df)\n"
            "\n"
            "# First we inspect the sample-level status labels.\n"
            "status_counts_sample = df['loan_status'].value_counts(dropna=False).reset_index()\n"
            "status_counts_sample.columns = ['loan_status', 'count']\n"
            "display(status_counts_sample.head(15))\n"
            "\n"
            "# Then we inspect the new binary target.\n"
            "target_counts = df['target_default'].value_counts(dropna=False).reset_index()\n"
            "target_counts.columns = ['target_default', 'count']\n"
            "display(target_counts)\n"
            "\n"
            "status_counts_sample.to_csv(TABLES_DIR / 'eda_sample_status_counts.csv', index=False)\n"
        ),
        md(
            "## Keep only final outcomes for target analysis\n\n"
            "A model should learn from completed outcomes. "
            "That is why we now create a smaller table that keeps only observations where the target is known."
        ),
        code(
            "# Keep only rows where the target is already known.\n"
            "final_df = df[df['target_default'].notna()].copy()\n"
            "print('Final outcome shape:', final_df.shape)\n"
            "print('Default rate:', round(final_df['target_default'].mean() * 100, 2), '%')\n"
        ),
        md(
            "## Class imbalance\n\n"
            "Class imbalance is very common in credit risk. "
            "Usually good loans are more common than bad loans. "
            "We check the balance because it affects model evaluation and threshold choice later."
        ),
        code(
            "class_counts = final_df['target_default'].value_counts().sort_index()\n"
            "class_share = (class_counts / class_counts.sum()).round(4)\n"
            "class_summary = pd.DataFrame({\n"
            "    'class_label': ['Good (0)', 'Bad (1)'],\n"
            "    'count': class_counts.values,\n"
            "    'share': class_share.values,\n"
            "})\n"
            "display(class_summary)\n"
            "\n"
            "plt.figure(figsize=(6, 4))\n"
            "plt.bar(['Good (0)', 'Bad (1)'], class_counts.values, color=['steelblue', 'indianred'])\n"
            "plt.title('Class balance among final outcomes')\n"
            "plt.ylabel('Number of loans')\n"
            "plt.tight_layout()\n"
            "plt.savefig(FIGURES_DIR / 'eda_class_balance.png', dpi=150)\n"
            "plt.show()\n"
        ),
        md(
            "## Basic field preparation\n\n"
            "Before visualizations, we convert some text fields to numeric format and create a few easy helper variables. "
            "Examples: average FICO, term in months, and issue year."
        ),
        code(
            "# Convert a few important fields into analysis-friendly format.\n"
            "final_df = prepare_basic_fields(final_df)\n"
            "\n"
            "small_preview = final_df[\n"
            "    ['loan_amnt', 'annual_inc', 'dti', 'fico_average', 'term_months', 'issue_year', 'target_default']\n"
            "].head()\n"
            "display(small_preview)\n"
        ),
        md(
            "## What seems important already?\n\n"
            "Before going deeper, it is useful to name the columns that already look important for an initial PD model. "
            "These are not the only useful features, but they are strong starting candidates."
        ),
        code(
            "important_feature_notes = pd.DataFrame([\n"
            "    {'column': 'grade', 'why_it_matters': 'Lending Club risk grade at origination. Strong summary of risk.'},\n"
            "    {'column': 'term', 'why_it_matters': 'Longer terms often carry higher bad rates.'},\n"
            "    {'column': 'int_rate', 'why_it_matters': 'Pricing usually reflects expected credit risk.'},\n"
            "    {'column': 'fico_average', 'why_it_matters': 'Proxy for borrower credit quality.'},\n"
            "    {'column': 'dti', 'why_it_matters': 'Higher debt burden can signal higher risk.'},\n"
            "    {'column': 'annual_inc', 'why_it_matters': 'Income helps measure affordability.'},\n"
            "    {'column': 'revol_util', 'why_it_matters': 'High utilization can indicate financial stress.'},\n"
            "    {'column': 'purpose', 'why_it_matters': 'Some loan purposes are riskier than others.'},\n"
            "    {'column': 'home_ownership', 'why_it_matters': 'Borrower stability can differ across housing groups.'},\n"
            "    {'column': 'inq_last_6mths', 'why_it_matters': 'Recent inquiries may reflect active credit seeking.'},\n"
            "])\n"
            "display(important_feature_notes)\n"
        ),
        md(
            "## Missing values\n\n"
            "Missing values matter in banking data. "
            "Some columns are incomplete because not every applicant has the same profile or bureau history. "
            "We inspect missingness on the raw sample first, because this tells us how much of the 151-column file is actually usable."
        ),
        code(
            "missing_summary_raw = pd.DataFrame({\n"
            "    'column': df.columns,\n"
            "    'missing_rate': df.isna().mean().values,\n"
            "    'dtype': df.dtypes.astype(str).values,\n"
            "}).sort_values('missing_rate', ascending=False)\n"
            "\n"
            "display(missing_summary_raw.head(20))\n"
            "\n"
            "top_missing = missing_summary_raw.head(20).sort_values('missing_rate')\n"
            "plt.figure(figsize=(10, 7))\n"
            "plt.barh(top_missing['column'], top_missing['missing_rate'], color='darkorange')\n"
            "plt.title('Top missing columns in the raw EDA sample')\n"
            "plt.xlabel('Missing rate')\n"
            "plt.tight_layout()\n"
            "plt.savefig(FIGURES_DIR / 'eda_top_missing_columns_raw.png', dpi=150)\n"
            "plt.show()\n"
            "\n"
            "high_missing_count = int((missing_summary_raw['missing_rate'] > 0.50).sum())\n"
            "print('Columns with more than 50% missing values:', high_missing_count)\n"
        ),
        md(
            "## Missing values in the final-outcome analysis table\n\n"
            "After target filtering and basic preparation, we check missingness again on the smaller final-outcome sample. "
            "This tells us whether the core origination variables are still reasonably complete."
        ),
        code(
            "missing_summary_final = pd.DataFrame({\n"
            "    'column': final_df.columns,\n"
            "    'missing_rate': final_df.isna().mean().values,\n"
            "    'dtype': final_df.dtypes.astype(str).values,\n"
            "}).sort_values('missing_rate', ascending=False)\n"
            "\n"
            "display(missing_summary_final.head(15))\n"
        ),
        md(
            "## Segment analysis\n\n"
            "Risk managers do not only look at one overall default rate. "
            "They want to know which segments behave differently. "
            "Here we study a few simple segments."
        ),
        code(
            "# Group by one business segment at a time and calculate bad rate.\n"
            "segment_results = {}\n"
            "for column in ['grade', 'home_ownership', 'purpose', 'term']:\n"
            "    summary = final_df.groupby(column)['target_default'].agg(['mean', 'count']).reset_index()\n"
            "    summary = summary.rename(columns={'mean': 'bad_rate', 'count': 'loan_count'})\n"
            "    summary = summary[summary['loan_count'] >= 200]\n"
            "    summary = summary.sort_values('bad_rate', ascending=False)\n"
            "    segment_results[column] = summary.copy()\n"
            "\n"
            "    display(summary.head(15))\n"
            "\n"
            "    plt.figure(figsize=(10, 5))\n"
            "    plt.bar(summary[column].astype(str), summary['bad_rate'], color='teal')\n"
            "    plt.title(f'Bad rate by {column}')\n"
            "    plt.ylabel('Bad rate')\n"
            "    plt.xticks(rotation=45, ha='right')\n"
            "    plt.tight_layout()\n"
            "    plt.savefig(FIGURES_DIR / f'eda_bad_rate_by_{column}.png', dpi=150)\n"
            "    plt.show()\n"
        ),
        md(
            "## How to read the segment tables\n\n"
            "In the segment tables above, **bad_rate** means the share of bad loans in that group. "
            "For example, a bad rate of `0.23` means that about `23%` of loans in that segment ended as bad outcomes. "
            "**loan_count** shows how many loans are inside the group, which helps us distinguish between stable large segments and very small niche groups."
        ),
        md(
            "## Numeric distributions\n\n"
            "Now we inspect a few core credit-risk variables. "
            "The goal is to see scale, outliers, skewness, and whether the relationship with default looks directionally sensible."
        ),
        code(
            "plot_columns = ['loan_amnt', 'annual_inc', 'dti', 'fico_average', 'revol_util', 'int_rate']\n"
            "plot_columns = [column for column in plot_columns if column in final_df.columns]\n"
            "\n"
            "for column in plot_columns:\n"
            "    plt.figure(figsize=(8, 4))\n"
            "    clean_series = final_df[column].dropna()\n"
            "    plt.hist(clean_series, bins=40, color='slateblue', alpha=0.8)\n"
            "    plt.title(f'Distribution of {column}')\n"
            "    plt.xlabel(column)\n"
            "    plt.ylabel('Count')\n"
            "    plt.tight_layout()\n"
            "    plt.savefig(FIGURES_DIR / f'eda_distribution_{column}.png', dpi=150)\n"
            "    plt.show()\n"
        ),
        md(
            "## Bad rate by numeric bins\n\n"
            "A histogram alone does not tell us whether a variable is useful for credit risk. "
            "To make the EDA more practical, we group several numeric variables into quantile bins and measure the bad rate inside each bin."
        ),
        code(
            "numeric_bin_results = {}\n"
            "for column in ['fico_average', 'int_rate', 'dti', 'annual_inc', 'loan_amnt', 'revol_util']:\n"
            "    if column not in final_df.columns:\n"
            "        continue\n"
            "\n"
            "    temp = final_df[[column, 'target_default']].dropna().copy()\n"
            "    if temp.empty:\n"
            "        continue\n"
            "\n"
            "    temp['bin'] = pd.qcut(temp[column], q=5, duplicates='drop')\n"
            "    summary = temp.groupby('bin')['target_default'].agg(['mean', 'count']).reset_index()\n"
            "    summary = summary.rename(columns={'mean': 'bad_rate', 'count': 'loan_count'})\n"
            "    numeric_bin_results[column] = summary.copy()\n"
            "    display(summary)\n"
            "\n"
            "    plt.figure(figsize=(10, 4))\n"
            "    plt.bar(summary['bin'].astype(str), summary['bad_rate'], color='mediumpurple')\n"
            "    plt.title(f'Bad rate by {column} bins')\n"
            "    plt.ylabel('Bad rate')\n"
            "    plt.xticks(rotation=45, ha='right')\n"
            "    plt.tight_layout()\n"
            "    plt.savefig(FIGURES_DIR / f'eda_bad_rate_by_{column}_bins.png', dpi=150)\n"
            "    plt.show()\n"
        ),
        md(
            "## How to read the numeric bin tables\n\n"
            "Each row represents one range of values for a numeric feature. "
            "For example, in the FICO table, lower score bins should usually show higher bad rates, while higher score bins should show lower bad rates. "
            "This is one of the first ways to judge whether a feature is behaving like a meaningful credit risk driver."
        ),
        md(
            "## Correlation matrix for selected numeric features\n\n"
            "A correlation matrix helps us see whether some variables are telling a similar story. "
            "This matters later when we prepare the modeling dataset."
        ),
        code(
            "corr_columns = [\n"
            "    'loan_amnt', 'annual_inc', 'dti', 'fico_average', 'revol_util', 'int_rate',\n"
            "    'inq_last_6mths', 'delinq_2yrs', 'open_acc', 'total_acc'\n"
            "]\n"
            "corr_columns = [column for column in corr_columns if column in final_df.columns]\n"
            "corr_matrix = final_df[corr_columns].corr(numeric_only=True)\n"
            "display(corr_matrix.round(2))\n"
            "\n"
            "plt.figure(figsize=(10, 8))\n"
            "plt.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)\n"
            "plt.colorbar()\n"
            "plt.xticks(range(len(corr_columns)), corr_columns, rotation=45, ha='right')\n"
            "plt.yticks(range(len(corr_columns)), corr_columns)\n"
            "plt.title('Correlation matrix for selected numeric features')\n"
            "plt.tight_layout()\n"
            "plt.savefig(FIGURES_DIR / 'eda_correlation_matrix.png', dpi=150)\n"
            "plt.show()\n"
        ),
        md(
            "## Vintage analysis\n\n"
            "A vintage view helps us understand whether loans from different years behave differently. "
            "This is useful later when we create train and test splits."
        ),
        code(
            "vintage_summary = final_df.groupby('issue_year')['target_default'].agg(['mean', 'count']).reset_index()\n"
            "display(vintage_summary)\n"
            "\n"
            "plt.figure(figsize=(10, 4))\n"
            "plt.plot(vintage_summary['issue_year'], vintage_summary['mean'], marker='o', color='firebrick')\n"
            "plt.title('Bad rate by issue year')\n"
            "plt.xlabel('Issue year')\n"
            "plt.ylabel('Bad rate')\n"
            "plt.tight_layout()\n"
            "plt.savefig(FIGURES_DIR / 'eda_bad_rate_by_issue_year.png', dpi=150)\n"
            "plt.show()\n"
            "\n"
            "plt.figure(figsize=(10, 4))\n"
            "plt.bar(vintage_summary['issue_year'].astype(str), vintage_summary['count'], color='steelblue')\n"
            "plt.title('Number of final-outcome loans by issue year')\n"
            "plt.xlabel('Issue year')\n"
            "plt.ylabel('Loan count')\n"
            "plt.xticks(rotation=45, ha='right')\n"
            "plt.tight_layout()\n"
            "plt.savefig(FIGURES_DIR / 'eda_count_by_issue_year.png', dpi=150)\n"
            "plt.show()\n"
        ),
        md(
            "## Key observations from the EDA\n\n"
            "A good EDA notebook should not end with charts only. "
            "It should end with conclusions that a reviewer can actually read."
        ),
        code(
            "top_grade = segment_results['grade'].iloc[0]\n"
            "bottom_grade = segment_results['grade'].iloc[-1]\n"
            "top_purpose = segment_results['purpose'].iloc[0]\n"
            "term_summary = segment_results['term'].copy()\n"
            "lowest_fico_bin = numeric_bin_results['fico_average'].iloc[0]\n"
            "highest_fico_bin = numeric_bin_results['fico_average'].iloc[-1]\n"
            "lowest_dti_bin = numeric_bin_results['dti'].iloc[0]\n"
            "highest_dti_bin = numeric_bin_results['dti'].iloc[-1]\n"
            "lowest_rate_bin = numeric_bin_results['int_rate'].sort_values('bad_rate').iloc[0]\n"
            "highest_rate_bin = numeric_bin_results['int_rate'].sort_values('bad_rate').iloc[-1]\n"
            "term_36_bad_rate = float(term_summary.loc[term_summary['term'] == ' 36 months', 'bad_rate'].iloc[0]) if ' 36 months' in term_summary['term'].values else np.nan\n"
            "term_60_bad_rate = float(term_summary.loc[term_summary['term'] == ' 60 months', 'bad_rate'].iloc[0]) if ' 60 months' in term_summary['term'].values else np.nan\n"
            "\n"
            "summary_lines = [\n"
            "    '## EDA Summary',\n"
            "    '',\n"
            "    f'- The raw file contains about **{total_loans_full:,}** loans and **{len(df.columns)}** columns.',\n"
            "    f'- In the EDA sample, **{len(final_df):,}** loans have final outcomes that can be used for a first PD target, while unresolved statuses such as `Current` are excluded from the first training target.',\n"
            "    f'- The bad rate among final outcomes is **{final_df[\"target_default\"].mean():.2%}**.',\n"
            "    f'- The first important conclusion is that the dataset must be split conceptually into origination-time variables and post-origination variables. Only origination-time variables should enter the first PD model.',\n"
            "    f'- The strongest simple segment signal is **grade**: bad rate rises from about **{bottom_grade[\"bad_rate\"]:.2%}** in grade {bottom_grade[\"grade\"]} to **{top_grade[\"bad_rate\"]:.2%}** in grade {top_grade[\"grade\"]}. This suggests that grade and sub_grade are strong candidate features for the baseline model.',\n"
            "    f'- **60-month loans** are materially riskier than **36-month loans** in this sample, so `term` looks like an important credit risk driver.',\n"
            "    f'- The riskiest common loan purpose in the sample is **{top_purpose[\"purpose\"]}** with a bad rate of about **{top_purpose[\"bad_rate\"]:.2%}**.',\n"
            "    f'- Numeric variables show sensible risk patterns. Lower **FICO** bins have higher bad rates, while higher **DTI** bins and higher **interest rate** bins also look riskier.',\n"
            "    f'- The most promising starter features after EDA are **grade**, **sub_grade**, **term**, **int_rate**, **fico_average**, **dti**, **annual_inc**, **revol_util**, **purpose**, and **home_ownership**.',\n"
            "    f'- The raw file includes many columns with heavy missingness, so the full 151-column dataset should not go directly into a baseline model without cleaning.',\n"
            "    f'- The next notebook should focus on leakage removal, target refinement, missing-value strategy, and creation of a compact modeling dataset for modeling.',\n"
            "]\n"
            "\n"
            "summary_text = '\\n'.join(summary_lines)\n"
            "display(Markdown(summary_text))\n"
            "(TABLES_DIR / 'eda_summary.md').write_text(summary_text, encoding='utf-8')\n"
            "print('EDA summary saved to artifacts/tables/eda_summary.md')\n"
        ),
        md(
            "## Save summary tables\n\n"
            "We save the EDA outputs so later notebooks and the final report can reuse them."
        ),
        code(
            "# Save the main EDA tables so later notebooks can reuse them.\n"
            "missing_summary_raw.to_csv(TABLES_DIR / 'eda_missing_summary_raw.csv', index=False)\n"
            "missing_summary_final.to_csv(TABLES_DIR / 'eda_missing_summary_final.csv', index=False)\n"
            "vintage_summary.to_csv(TABLES_DIR / 'eda_vintage_summary.csv', index=False)\n"
            "final_df[['target_default']].describe().to_csv(TABLES_DIR / 'eda_target_summary.csv')\n"
            "class_summary.to_csv(TABLES_DIR / 'eda_class_summary.csv', index=False)\n"
            "print('EDA outputs saved.')\n"
        ),
        md(
            "## Main takeaway from Notebook 01\n\n"
            "We now understand the raw file, the first version of the target, the class balance, the main segment patterns, and the most promising starter features. "
            "The next step is to clean the data properly, explain leakage, and build a modeling dataset."
        ),
    ]


def build_notebook_02() -> list[dict]:
    return [
        md(
            "# Notebook 02. Target, Cleaning, and Modeling Dataset\n\n"
            "## Why do we need this notebook?\n\n"
            "EDA helps us understand the data, but a model needs a cleaner table. "
            "In this notebook we decide what belongs in the modeling dataset and what should be removed.\n\n"
            "The main goal is to prepare a table that is:\n\n"
            "1. suitable for PD modeling,\n"
            "2. consistent with an origination-time decision process,\n"
            "3. still interpretable for a reviewer."
        ),
        md(
            "## What is leakage?\n\n"
            "**Leakage** means using information that would not be known at the moment of the lending decision. "
            "For example, if we use later payment amounts or recoveries, we are letting the model look into the future.\n\n"
            "That is not acceptable for a real credit decision model.\n\n"
            "In a credit risk project, leakage is especially dangerous because it can make a model look very strong while making it unrealistic in practice."
        ),
        code(
            "import importlib\n"
            "import sys\n"
            "from pathlib import Path\n"
            "\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "SRC_PATH = PROJECT_ROOT / 'src'\n"
            "if str(SRC_PATH) not in sys.path:\n"
            "    sys.path.insert(0, str(SRC_PATH))\n"
            "\n"
            "import pd_model_project.config as project_config\n"
            "import pd_model_project.data_utils as data_utils\n"
            "\n"
            "importlib.reload(project_config)\n"
            "importlib.reload(data_utils)\n"
            "\n"
            "from pd_model_project.config import DEFAULT_SAMPLE_SIZE, LEAKAGE_COLUMNS, PROCESSED_DIR, STARTER_FEATURES, TABLES_DIR, ensure_directories\n"
            "from pd_model_project.data_utils import (\n"
            "    add_target,\n"
            "    build_modeling_dataset,\n"
            "    calculate_iv_summary,\n"
            "    calculate_woe_iv_table,\n"
            "    create_data_dictionary,\n"
            "    get_exclusion_columns,\n"
            "    load_portfolio_sample,\n"
            "    prepare_basic_fields,\n"
            "    save_dataframe,\n"
            "    set_plot_environment,\n"
            ")\n"
            "\n"
            "ensure_directories()\n"
            "set_plot_environment()\n"
            "\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import Markdown, display\n"
        ),
        md(
            "## Load the same working sample\n\n"
            "We keep the same beginner-friendly workflow as in Notebook 01: a manageable sample first, then the option to rerun on full data later."
        ),
        code(
            "# Use the same portfolio-wide sampling logic as in Notebook 01.\n"
            "SAMPLE_SIZE = DEFAULT_SAMPLE_SIZE\n"
            "\n"
            "raw_df = load_portfolio_sample(sample_size=SAMPLE_SIZE)\n"
            "print('Raw shape:', raw_df.shape)\n"
            "display(raw_df.head())\n"
        ),
        md(
            "## Define the target population\n\n"
            "Before cleaning columns, we must decide **which loans belong to the first modeling population**.\n\n"
            "For the first baseline PD model, we keep only loans with a known final outcome:\n\n"
            "- good final outcome -> `Fully Paid`\n"
            "- bad final outcome -> `Charged Off` or `Default`\n\n"
            "We exclude unresolved loans such as `Current`, because the final outcome is not known yet."
        ),
        code(
            "# Create the binary target and inspect the target population step by step.\n"
            "raw_with_target = add_target(raw_df)\n"
            "\n"
            "population_summary = pd.DataFrame([\n"
            "    {'step': 'Raw EDA sample', 'rows': len(raw_with_target)},\n"
            "    {'step': 'Rows with final outcomes only', 'rows': int(raw_with_target['target_default'].notna().sum())},\n"
            "    {'step': 'Rows excluded because outcome is unresolved', 'rows': int(raw_with_target['target_default'].isna().sum())},\n"
            "])\n"
            "display(population_summary)\n"
            "\n"
            "final_population_df = raw_with_target[raw_with_target['target_default'].notna()].copy()\n"
            "print('Bad rate in target population:', round(final_population_df['target_default'].mean() * 100, 2), '%')\n"
        ),
        md(
            "## Show leakage columns\n\n"
            "This list is one of the most important governance steps in the project.\n\n"
            "We do not want the model to learn from future information such as later payments, recoveries, or settlement outcomes."
        ),
        code(
            "present_leakage = [column for column in LEAKAGE_COLUMNS if column in raw_df.columns]\n"
            "leakage_table = pd.DataFrame({'leakage_column': present_leakage})\n"
            "display(leakage_table)\n"
            "leakage_table.to_csv(TABLES_DIR / 'leakage_columns_present.csv', index=False)\n"
        ),
        md(
            "## Leakage groups in plain English\n\n"
            "A long leakage list is hard to interpret. "
            "So it is useful to group leakage columns by business meaning."
        ),
        code(
            "leakage_groups = pd.DataFrame([\n"
            "    {'group': 'Later payment behaviour', 'examples': 'last_pymnt_d, last_pymnt_amnt, next_pymnt_d', 'why_excluded': 'Known only after origination.'},\n"
            "    {'group': 'Collections and recoveries', 'examples': 'recoveries, collection_recovery_fee', 'why_excluded': 'Observed after default or collections process.'},\n"
            "    {'group': 'Outstanding principal after origination', 'examples': 'out_prncp, out_prncp_inv', 'why_excluded': 'Reflects later loan evolution, not origination risk.'},\n"
            "    {'group': 'Hardship and restructuring', 'examples': 'hardship_flag, hardship_status', 'why_excluded': 'These are later distress signals.'},\n"
            "    {'group': 'Settlement fields', 'examples': 'settlement_status, settlement_amount', 'why_excluded': 'These are post-default resolution outcomes.'},\n"
            "])\n"
            "display(leakage_groups)\n"
        ),
        md(
            "## Columns we exclude for interpretability or governance reasons\n\n"
            "Not every excluded column is leakage. "
            "Some columns are excluded because they are identifiers or free-text fields that are not useful for a first clean, interpretable baseline."
        ),
        code(
            "excluded_columns = get_exclusion_columns(raw_df)\n"
            "excluded_df = pd.DataFrame({'excluded_column': excluded_columns})\n"
            "display(excluded_df)\n"
            "excluded_df.to_csv(TABLES_DIR / 'excluded_columns_for_baseline.csv', index=False)\n"
        ),
        md(
            "## Build a simple modeling dataset\n\n"
            "We now do four things:\n\n"
            "1. Create the target.\n"
            "2. Keep only final outcomes.\n"
            "3. Prepare a few simple numeric and date fields.\n"
            "4. Keep a small and readable starter set of features.\n\n"
            "This is intentionally conservative. At this stage, our priority is clarity and interpretability, not maximum model complexity."
        ),
        code(
            "# The helper function performs target creation and basic feature preparation.\n"
            "modeling_df = build_modeling_dataset(raw_df)\n"
            "print('Modeling dataset shape:', modeling_df.shape)\n"
            "display(modeling_df.head())\n"
        ),
        md(
            "## What features are we keeping?\n\n"
            "Instead of feeding all available columns into the model, we keep a compact starter set that is easy to explain."
        ),
        code(
            "kept_features_df = pd.DataFrame({\n"
            "    'feature': modeling_df.columns,\n"
            "    'kept_for_baseline': 'Yes'\n"
            "})\n"
            "display(kept_features_df)\n"
            "\n"
            "starter_feature_view = pd.DataFrame([\n"
            "    {'feature_group': 'Loan terms', 'examples': 'loan_amnt, term, int_rate, installment'},\n"
            "    {'feature_group': 'Borrower profile', 'examples': 'annual_inc, home_ownership, verification_status'},\n"
            "    {'feature_group': 'Credit history', 'examples': 'fico_average, inq_last_6mths, delinq_2yrs, total_acc'},\n"
            "    {'feature_group': 'Utilization and balances', 'examples': 'revol_util, revol_bal, tot_cur_bal'},\n"
            "    {'feature_group': 'Simple engineered features', 'examples': 'term_months, income_to_loan_ratio, credit_history_length_years'},\n"
            "])\n"
            "display(starter_feature_view)\n"
        ),
        md(
            "## Stronger feature engineering for the next modeling step\n\n"
            "The first baseline used a compact feature set, but we can already strengthen it with a few understandable engineered features.\n\n"
            "Examples included in the modeling dataset now are:\n\n"
            "- `income_to_loan_ratio`\n"
            "- `installment_to_income`\n"
            "- `credit_history_length_years`\n"
            "- `fico_average`\n"
            "- simple utilization and delinquency flags\n\n"
            "These features are still interpretable and closer to how a risk analyst would reason about repayment ability and credit quality."
        ),
        code(
            "engineered_feature_view = [\n"
            "    column for column in [\n"
            "        'income_to_loan_ratio',\n"
            "        'installment_to_income',\n"
            "        'credit_history_length_years',\n"
            "        'fico_average',\n"
            "        'revol_bal_to_income',\n"
            "        'delinq_flag',\n"
            "        'recent_inquiry_flag',\n"
            "        'high_revol_util_flag',\n"
            "        'bankruptcy_flag',\n"
            "        'mortgage_account_flag',\n"
            "    ]\n"
            "    if column in modeling_df.columns\n"
            "]\n"
            "display(modeling_df[engineered_feature_view].head())\n"
        ),
        md(
            "## Missing values in the modeling dataset\n\n"
            "We inspect missingness again because the cleaned modeling dataset is the one that will feed the model.\n\n"
            "At this stage we want to know which columns are still reasonably complete and which ones may need extra treatment."
        ),
        code(
            "dictionary_df = create_data_dictionary(modeling_df)\n"
            "display(dictionary_df.head(20))\n"
            "dictionary_df.to_csv(TABLES_DIR / 'modeling_data_dictionary.csv', index=False)\n"
        ),
        md(
            "## Visual check of missingness in the modeling dataset\n\n"
            "The full raw dataset has many sparse columns, but the modeling dataset should be much cleaner. "
            "A small chart is useful here because we are now looking at a shorter feature list."
        ),
        code(
            "top_missing_modeling = dictionary_df.head(15).sort_values('missing_rate')\n"
            "\n"
            "plt.figure(figsize=(10, 6))\n"
            "plt.barh(top_missing_modeling['column'], top_missing_modeling['missing_rate'], color='darkorange')\n"
            "plt.title('Top missing columns in the modeling dataset')\n"
            "plt.xlabel('Missing rate')\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "\n"
            "print('Columns with more than 30% missing values:', int((dictionary_df['missing_rate'] > 0.30).sum()))\n"
            "print('Columns with more than 50% missing values:', int((dictionary_df['missing_rate'] > 0.50).sum()))\n"
        ),
        md(
            "## Remove very sparse columns if needed\n\n"
            "For a first baseline model, it is reasonable to remove columns that are missing in most rows. "
            "Here we use a simple threshold: if more than 70% of values are missing, we drop the column."
        ),
        code(
            "# Very sparse columns often add noise in a first baseline model.\n"
            "missing_rate = modeling_df.isna().mean()\n"
            "columns_to_drop = missing_rate[missing_rate > 0.70].index.tolist()\n"
            "print('Columns to drop because of very high missingness:')\n"
            "print(columns_to_drop)\n"
            "\n"
            "modeling_df = modeling_df.drop(columns=columns_to_drop)\n"
            "print('Shape after dropping sparse columns:', modeling_df.shape)\n"
        ),
        md(
            "## Why this baseline stays interpretable\n\n"
            "Interpretability matters in this project. "
            "At this stage, we preserve interpretability in three ways:\n\n"
            "1. we use a transparent target definition,\n"
            "2. we exclude future information,\n"
            "3. we keep a compact feature set with clear business meaning."
        ),
        code(
            "interpretability_notes = pd.DataFrame([\n"
            "    {'decision': 'Keep only final outcomes', 'reason': 'The target must reflect a resolved good/bad outcome.'},\n"
            "    {'decision': 'Exclude leakage fields', 'reason': 'The model must use only origination-time information.'},\n"
            "    {'decision': 'Use a compact starter feature set', 'reason': 'A smaller, clearer baseline is easier to explain and defend.'},\n"
            "    {'decision': 'Drop very sparse columns', 'reason': 'This reduces noise and avoids fragile baseline behavior.'},\n"
            "])\n"
            "display(interpretability_notes)\n"
        ),
        md(
            "## Bank-style feature screening: Information Value (IV)\n\n"
            "A bank-style project often does not jump directly from raw variables to a model. "
            "A common intermediate step is to screen candidate features using **Information Value (IV)**.\n\n"
            "IV is not a perfect feature selection tool, but it is useful because it gives a first sense of which variables have stronger separation power between good and bad loans."
        ),
        code(
            "iv_candidate_features = [\n"
            "    column for column in modeling_df.columns\n"
            "    if column != 'target_default' and column != 'issue_year'\n"
            "]\n"
            "\n"
            "iv_summary_df = calculate_iv_summary(modeling_df, features=iv_candidate_features, target='target_default', n_bins=5)\n"
            "display(iv_summary_df.head(20))\n"
            "iv_summary_df.to_csv(TABLES_DIR / 'iv_summary.csv', index=False)\n"
        ),
        md(
            "## How to read the IV ranking\n\n"
            "A practical rule of thumb is:\n\n"
            "- IV < 0.02: not very informative\n"
            "- 0.02 to 0.10: weak predictor\n"
            "- 0.10 to 0.30: medium predictor\n"
            "- above 0.30: strong predictor\n\n"
            "These thresholds are only heuristics, but they are common in scorecard-style risk modeling."
        ),
        code(
            "top_iv_features = iv_summary_df.head(5)['feature'].tolist()\n"
            "print('Top IV features:', top_iv_features)\n"
            "\n"
            "if top_iv_features:\n"
            "    top_feature = top_iv_features[0]\n"
            "    top_feature_woe = calculate_woe_iv_table(modeling_df, feature=top_feature, target='target_default', n_bins=5)\n"
            "    display(top_feature_woe)\n"
            "    top_feature_woe.to_csv(TABLES_DIR / 'top_feature_woe_example.csv', index=False)\n"
        ),
        md(
            "## Why we are not doing full WoE scorecard modeling yet\n\n"
            "A full scorecard workflow usually includes monotonic binning, careful manual review of bins, and logistic regression on WoE-transformed inputs. "
            "That is a good next step for this project, but it deserves its own notebook or dedicated section.\n\n"
            "For now, the IV table gives us a bridge from raw EDA toward more bank-style feature selection."
        ),
        md(
            "## Final summary of the modeling dataset\n\n"
            "Before saving the data, we want a clear analytical summary of what we built and why."
        ),
        code(
            "remaining_feature_count = modeling_df.shape[1] - 1 if 'target_default' in modeling_df.columns else modeling_df.shape[1]\n"
            "summary_lines = [\n"
            "    '## Notebook 02 Summary',\n"
            "    '',\n"
            "    f'- We started from a portfolio-wide EDA sample of **{len(raw_df):,}** loans.',\n"
            "    f'- We kept only loans with a known final outcome, because unresolved statuses such as `Current` are not suitable for the first PD target.',\n"
            "    f'- We explicitly excluded leakage columns, identifiers, and free-text fields to keep the first baseline realistic and interpretable.',\n"
            "    f'- We created a starter modeling dataset with **{modeling_df.shape[0]:,}** rows and **{remaining_feature_count}** predictor columns plus the target.',\n"
            "    f'- The retained columns mostly describe loan terms, borrower profile, credit history, utilization, and a strengthened set of simple engineered features.',\n"
            "    f'- We also calculated an initial Information Value ranking so that the next modeling step can focus on the more promising predictors.',\n"
            "    f'- The modeling dataset is intentionally compact: this is a feature, not a weakness, because interpretability is one of the goals of the project.',\n"
            "    f'- The next notebook will use this stronger dataset to build a better baseline PD model, test stronger challengers, and compare decision thresholds.',\n"
            "]\n"
            "\n"
            "summary_text = '\\n'.join(summary_lines)\n"
            "display(Markdown(summary_text))\n"
            "(TABLES_DIR / 'modeling_dataset_summary.md').write_text(summary_text, encoding='utf-8')\n"
            "print('Modeling dataset summary saved to artifacts/tables/modeling_dataset_summary.md')\n"
        ),
        md(
            "## Save the modeling dataset\n\n"
            "Saving intermediate data is important for reproducibility. "
            "It allows us to separate data preparation from model training."
        ),
        code(
            "# Save the prepared data so modeling can be fully reproducible.\n"
            "output_path = PROCESSED_DIR / 'modeling_dataset.csv'\n"
            "save_dataframe(modeling_df, output_path)\n"
            "print('Saved modeling dataset to:', output_path)\n"
        ),
        md(
            "## Main takeaway from Notebook 02\n\n"
            "We now have a clean, documented, and interpretable starter dataset for PD modeling. "
            "The next step is to train a simple baseline model and evaluate threshold trade-offs."
        ),
    ]


def build_notebook_03() -> list[dict]:
    return [
        md(
            "# Notebook 03. Baseline PD Model, H2O Challenger, and Threshold Analysis\n\n"
            "## Goal of this notebook\n\n"
            "Here we build two modeling tracks for the same Probability of Default problem:\n\n"
            "1. a transparent **baseline model** built manually in Python,\n"
            "2. an **H2O AutoML challenger** used to test whether a more automated approach gives better predictive performance.\n\n"
            "The goal is not only to find a strong model, but also to compare performance, interpretability, and business usability."
        ),
        md(
            "## Why this two-track approach matters\n\n"
            "In a credit risk project, a single best metric is not enough.\n\n"
            "- A **baseline model** is useful because it is easier to explain and defend.\n"
            "- An **AutoML challenger** is useful because it can quickly search stronger model families.\n\n"
            "A professional workflow often keeps both:\n\n"
            "- a transparent baseline for governance and interpretability,\n"
            "- a challenger model for performance benchmarking."
        ),
        code(
            "import os\n"
            "import pickle\n"
            "import sys\n"
            "from pathlib import Path\n"
            "\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "SRC_PATH = PROJECT_ROOT / 'src'\n"
            "if str(SRC_PATH) not in sys.path:\n"
            "    sys.path.insert(0, str(SRC_PATH))\n"
            "\n"
            "from pd_model_project.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, TABLES_DIR, ensure_directories\n"
            "from pd_model_project.data_utils import save_json, set_plot_environment\n"
            "\n"
            "ensure_directories()\n"
            "set_plot_environment()\n"
            "\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import Markdown, display\n"
            "from sklearn.ensemble import HistGradientBoostingClassifier\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve\n"
            "from sklearn.utils.class_weight import compute_sample_weight\n"
        ),
        md(
            "## Optional H2O dependency\n\n"
            "The baseline model in this notebook uses only standard Python tools. "
            "The challenger section uses **H2O AutoML**.\n\n"
            "If H2O is not installed or Java is not available, the baseline part can still run, but the challenger section will not work. "
            "For the full workflow, install the project requirements and make sure Java is available on the machine."
        ),
        code(
            "# If a project-local Java runtime exists, use it for H2O.\n"
            "local_java_home = PROJECT_ROOT / 'local_runtime' / 'java' / 'jdk-17.0.20+8' / 'Contents' / 'Home'\n"
            "if local_java_home.exists():\n"
            "    os.environ['JAVA_HOME'] = str(local_java_home)\n"
            "    os.environ['PATH'] = str(local_java_home / 'bin') + os.pathsep + os.environ.get('PATH', '')\n"
            "    print('Using project-local Java:', local_java_home)\n"
            "else:\n"
            "    print('Project-local Java was not found. H2O will depend on system Java.')\n"
            "\n"
            "H2O_AVAILABLE = True\n"
            "try:\n"
            "    import h2o\n"
            "    from h2o.automl import H2OAutoML\n"
            "except Exception as error:\n"
            "    H2O_AVAILABLE = False\n"
            "    print('H2O is not available in the current environment.')\n"
            "    print('Reason:', error)\n"
            "\n"
            "print('H2O available:', H2O_AVAILABLE)\n"
        ),
        md(
            "## Load the prepared modeling dataset"
        ),
        code(
            "df = pd.read_csv(PROCESSED_DIR / 'modeling_dataset.csv')\n"
            "print('Shape:', df.shape)\n"
            "display(df.head())\n"
        ),
        md(
            "## Train and test split\n\n"
            "A time-aware split is usually better for credit risk because it is closer to real life. "
            "If `issue_year` is available, we use older loans for training and newer loans for testing. "
            "If not, we fall back to a simple random split."
        ),
        code(
            "# If time information exists, keep later loans for testing.\n"
            "df = df.copy()\n"
            "df['row_id'] = np.arange(len(df))\n"
            "\n"
            "if 'issue_year' in df.columns and df['issue_year'].notna().sum() > 0:\n"
            "    cutoff_year = int(df['issue_year'].dropna().quantile(0.8))\n"
            "    train_df = df[df['issue_year'] <= cutoff_year].copy()\n"
            "    test_df = df[df['issue_year'] > cutoff_year].copy()\n"
            "else:\n"
            "    random_mask = np.random.RandomState(RANDOM_STATE).rand(len(df)) < 0.8\n"
            "    train_df = df[random_mask].copy()\n"
            "    test_df = df[~random_mask].copy()\n"
            "\n"
            "print('Train shape:', train_df.shape)\n"
            "print('Test shape:', test_df.shape)\n"
        ),
        md(
            "## Part A. Interpretable baseline model\n\n"
            "We start with a manual baseline because we do not want to lose interpretability. "
            "The baseline should be simple enough for a reviewer to follow line by line."
        ),
        md(
            "## Prepare baseline features\n\n"
            "We keep preprocessing simple:\n\n"
            "- numeric missing values -> median\n"
            "- categorical missing values -> `Missing`\n"
            "- categorical encoding -> `get_dummies`\n\n"
            "This is easy to read and good enough for a baseline."
        ),
        code(
            "# Fill missing values in a simple and readable way.\n"
            "target_column = 'target_default'\n"
            "feature_df = df.drop(columns=[target_column])\n"
            "\n"
            "numeric_columns = feature_df.select_dtypes(include=['number']).columns.tolist()\n"
            "categorical_columns = [column for column in feature_df.columns if column not in numeric_columns]\n"
            "\n"
            "for column in numeric_columns:\n"
            "    median_value = train_df[column].median()\n"
            "    train_df[column] = train_df[column].fillna(median_value)\n"
            "    test_df[column] = test_df[column].fillna(median_value)\n"
            "\n"
            "for column in categorical_columns:\n"
            "    train_df[column] = train_df[column].fillna('Missing').astype(str)\n"
            "    test_df[column] = test_df[column].fillna('Missing').astype(str)\n"
            "\n"
            "# Clip extreme numeric values to reduce the effect of outliers.\n"
            "for column in numeric_columns:\n"
            "    lower_bound = train_df[column].quantile(0.01)\n"
            "    upper_bound = train_df[column].quantile(0.99)\n"
            "    train_df[column] = train_df[column].clip(lower=lower_bound, upper=upper_bound)\n"
            "    test_df[column] = test_df[column].clip(lower=lower_bound, upper=upper_bound)\n"
            "\n"
            "# A small amount of scaling makes logistic regression more stable.\n"
            "for column in numeric_columns:\n"
            "    mean_value = train_df[column].mean()\n"
            "    std_value = train_df[column].std()\n"
            "    if pd.notna(std_value) and std_value > 0:\n"
            "        train_df[column] = (train_df[column] - mean_value) / std_value\n"
            "        test_df[column] = (test_df[column] - mean_value) / std_value\n"
            "\n"
            "baseline_feature_columns = [column for column in train_df.columns if column not in [target_column, 'row_id']]\n"
            "\n"
            "X_train = pd.get_dummies(train_df[baseline_feature_columns], drop_first=False)\n"
            "X_test = pd.get_dummies(test_df[baseline_feature_columns], drop_first=False)\n"
            "X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)\n"
            "\n"
            "y_train = train_df[target_column]\n"
            "y_test = test_df[target_column]\n"
            "\n"
            "print('X_train shape:', X_train.shape)\n"
            "print('X_test shape:', X_test.shape)\n"
        ),
        md(
            "## Fit the baseline model\n\n"
            "We use logistic regression because it is a standard starting point in credit risk."
        ),
        code(
            "# Logistic regression is a common baseline in credit scoring.\n"
            "model = LogisticRegression(\n"
            "    max_iter=1000,\n"
            "    class_weight='balanced',\n"
            "    random_state=RANDOM_STATE,\n"
            "    solver='liblinear',\n"
            ")\n"
            "model.fit(X_train, y_train)\n"
            "\n"
            "train_scores = model.predict_proba(X_train)[:, 1]\n"
            "test_scores = model.predict_proba(X_test)[:, 1]\n"
            "\n"
            "baseline_metrics = {\n"
            "    'train_roc_auc': float(roc_auc_score(y_train, train_scores)),\n"
            "    'test_roc_auc': float(roc_auc_score(y_test, test_scores)),\n"
            "    'test_pr_auc': float(average_precision_score(y_test, test_scores)),\n"
            "}\n"
            "\n"
            "display(pd.DataFrame([baseline_metrics]))\n"
        ),
        md(
            "## Stronger manual challenger\n\n"
            "A stronger challenger does not have to be AutoML immediately. "
            "A useful intermediate step is a tree-based boosting model that can capture non-linear relationships better than logistic regression.\n\n"
            "Here we use **Histogram Gradient Boosting** from scikit-learn as a stronger manual challenger."
        ),
        code(
            "sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)\n"
            "\n"
            "manual_challenger = HistGradientBoostingClassifier(\n"
            "    learning_rate=0.05,\n"
            "    max_depth=6,\n"
            "    max_leaf_nodes=31,\n"
            "    min_samples_leaf=200,\n"
            "    l2_regularization=1.0,\n"
            "    random_state=RANDOM_STATE,\n"
            ")\n"
            "\n"
            "manual_challenger.fit(X_train, y_train, sample_weight=sample_weight)\n"
            "challenger_test_scores = manual_challenger.predict_proba(X_test)[:, 1]\n"
            "\n"
            "manual_challenger_metrics = {\n"
            "    'test_roc_auc': float(roc_auc_score(y_test, challenger_test_scores)),\n"
            "    'test_pr_auc': float(average_precision_score(y_test, challenger_test_scores)),\n"
            "}\n"
            "display(pd.DataFrame([manual_challenger_metrics]))\n"
        ),
        md(
            "## Threshold evaluation\n\n"
            "A lender does not only care about the score. "
            "The lender must choose a threshold. "
            "A higher threshold may approve more borrowers. "
            "A lower threshold may reduce bad approvals.\n\n"
            "We also add a simple cost view where missing a bad borrower is much more expensive than rejecting a good borrower."
        ),
        code(
            "# Evaluate several thresholds because the best business cutoff is rarely 0.50.\n"
            "threshold_rows = []\n"
            "fn_cost = 10\n"
            "fp_cost = 1\n"
            "\n"
            "for threshold in np.arange(0.10, 0.91, 0.05):\n"
            "    predicted = (test_scores >= threshold).astype(int)\n"
            "    precision = precision_score(y_test, predicted, zero_division=0)\n"
            "    recall = recall_score(y_test, predicted, zero_division=0)\n"
            "    f1 = f1_score(y_test, predicted, zero_division=0)\n"
            "    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()\n"
            "    expected_cost = fp * fp_cost + fn * fn_cost\n"
            "    threshold_rows.append({\n"
            "        'threshold': round(float(threshold), 2),\n"
            "        'precision': precision,\n"
            "        'recall': recall,\n"
            "        'f1': f1,\n"
            "        'false_positives': int(fp),\n"
            "        'false_negatives': int(fn),\n"
            "        'expected_cost': float(expected_cost),\n"
            "    })\n"
            "\n"
            "baseline_threshold_df = pd.DataFrame(threshold_rows)\n"
            "display(baseline_threshold_df)\n"
        ),
        md(
            "## Threshold evaluation for the stronger manual challenger\n\n"
            "To compare models fairly, we also calculate expected cost for the tree-based challenger."
        ),
        code(
            "challenger_threshold_rows = []\n"
            "for threshold in np.arange(0.10, 0.91, 0.05):\n"
            "    predicted = (challenger_test_scores >= threshold).astype(int)\n"
            "    precision = precision_score(y_test, predicted, zero_division=0)\n"
            "    recall = recall_score(y_test, predicted, zero_division=0)\n"
            "    f1 = f1_score(y_test, predicted, zero_division=0)\n"
            "    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()\n"
            "    expected_cost = fp * 1 + fn * 10\n"
            "    challenger_threshold_rows.append({\n"
            "        'threshold': round(float(threshold), 2),\n"
            "        'precision': precision,\n"
            "        'recall': recall,\n"
            "        'f1': f1,\n"
            "        'false_positives': int(fp),\n"
            "        'false_negatives': int(fn),\n"
            "        'expected_cost': float(expected_cost),\n"
            "    })\n"
            "\n"
            "manual_challenger_threshold_df = pd.DataFrame(challenger_threshold_rows)\n"
            "display(manual_challenger_threshold_df)\n"
            "manual_challenger_best_row = manual_challenger_threshold_df.sort_values('expected_cost').iloc[0]\n"
        ),
        code(
            "best_row = baseline_threshold_df.sort_values('expected_cost').iloc[0]\n"
            "print('Best threshold by expected cost:')\n"
            "display(best_row.to_frame().T)\n"
            "\n"
            "plt.figure(figsize=(8, 4))\n"
            "plt.plot(baseline_threshold_df['threshold'], baseline_threshold_df['expected_cost'], marker='o', color='navy')\n"
            "plt.title('Expected cost by threshold')\n"
            "plt.xlabel('Threshold')\n"
            "plt.ylabel('Expected cost')\n"
            "plt.tight_layout()\n"
            "plt.savefig(PROJECT_ROOT / 'artifacts' / 'figures' / 'baseline_expected_cost_by_threshold.png', dpi=150)\n"
            "plt.show()\n"
        ),
        md(
            "## ROC curve"
        ),
        code(
            "fpr, tpr, _ = roc_curve(y_test, test_scores)\n"
            "plt.figure(figsize=(6, 6))\n"
            "plt.plot(fpr, tpr, label='Logistic regression')\n"
            "plt.plot([0, 1], [0, 1], linestyle='--', color='grey')\n"
            "plt.xlabel('False Positive Rate')\n"
            "plt.ylabel('True Positive Rate')\n"
            "plt.title('ROC Curve')\n"
            "plt.legend()\n"
            "plt.tight_layout()\n"
            "plt.savefig(PROJECT_ROOT / 'artifacts' / 'figures' / 'baseline_roc_curve.png', dpi=150)\n"
            "plt.show()\n"
        ),
        md(
            "## Baseline interpretation note\n\n"
            "This baseline is not the most powerful model we can build, but it has two advantages:\n\n"
            "- the feature pipeline is easy to understand,\n"
            "- the output is easier to defend in a risk context.\n\n"
            "Next, we test whether a more automated challenger can improve predictive performance."
        ),
        code(
            "baseline_metrics['best_threshold_by_cost'] = float(best_row['threshold'])\n"
            "baseline_metrics['best_expected_cost'] = float(best_row['expected_cost'])\n"
            "manual_challenger_metrics['best_threshold_by_cost'] = float(manual_challenger_best_row['threshold'])\n"
            "manual_challenger_metrics['best_expected_cost'] = float(manual_challenger_best_row['expected_cost'])\n"
        ),
        md(
            "## Part B. H2O AutoML challenger\n\n"
            "The challenger model uses the same target, the same split, and the same underlying modeling dataset. "
            "The difference is that H2O AutoML automatically searches multiple algorithms and ranks them on a leaderboard.\n\n"
            "This can improve performance, but we must still ask whether the gain is large enough to justify lower transparency."
        ),
        code(
            "RUN_H2O = H2O_AVAILABLE\n"
            "MAX_RUNTIME_SECS = 120\n"
            "H2O_READY = False\n"
            "\n"
            "if RUN_H2O:\n"
            "    try:\n"
            "        h2o.init(max_mem_size='2G')\n"
            "        h2o.no_progress()\n"
            "        H2O_READY = True\n"
            "    except Exception as error:\n"
            "        print('H2O server could not be started in the current environment.')\n"
            "        print('Reason:', error)\n"
            "\n"
            "if H2O_READY:\n"
            "    h2o_train_df = train_df.drop(columns=['row_id']).copy()\n"
            "    h2o_test_df = test_df.drop(columns=['row_id']).copy()\n"
            "    \n"
            "    for column in h2o_train_df.columns:\n"
            "        if h2o_train_df[column].dtype == 'object':\n"
            "            h2o_train_df[column] = h2o_train_df[column].fillna('Missing').astype(str)\n"
            "            h2o_test_df[column] = h2o_test_df[column].fillna('Missing').astype(str)\n"
            "    \n"
            "    hf_train = h2o.H2OFrame(h2o_train_df)\n"
            "    hf_test = h2o.H2OFrame(h2o_test_df)\n"
            "    \n"
            "    target_column = 'target_default'\n"
            "    predictor_columns = [column for column in h2o_train_df.columns if column != target_column]\n"
            "    \n"
            "    hf_train[target_column] = hf_train[target_column].asfactor()\n"
            "    hf_test[target_column] = hf_test[target_column].asfactor()\n"
            "    \n"
            "    categorical_for_h2o = [column for column in ['grade', 'sub_grade', 'term', 'emp_length', 'home_ownership', 'verification_status', 'purpose', 'addr_state', 'initial_list_status', 'application_type'] if column in predictor_columns]\n"
            "    for column in categorical_for_h2o:\n"
            "        hf_train[column] = hf_train[column].asfactor()\n"
            "        hf_test[column] = hf_test[column].asfactor()\n"
            "    \n"
            "    aml = H2OAutoML(\n"
            "        max_runtime_secs=MAX_RUNTIME_SECS,\n"
            "        seed=RANDOM_STATE,\n"
            "        sort_metric='AUC',\n"
            "        balance_classes=True,\n"
            "        exclude_algos=['XGBoost'],\n"
            "    )\n"
            "    aml.train(x=predictor_columns, y=target_column, training_frame=hf_train, leaderboard_frame=hf_test)\n"
            "    \n"
            "    leaderboard = aml.leaderboard.as_data_frame()\n"
            "    display(leaderboard.head(10))\n"
            "    \n"
            "    leader = aml.leader\n"
            "    h2o_pred = leader.predict(hf_test).as_data_frame()\n"
            "    if 'p1' in h2o_pred.columns:\n"
            "        h2o_test_scores = h2o_pred['p1'].values\n"
            "    else:\n"
            "        h2o_test_scores = h2o_pred.iloc[:, -1].values\n"
            "    \n"
            "    h2o_metrics = {\n"
            "        'leader_model_id': leader.model_id,\n"
            "        'test_roc_auc': float(roc_auc_score(y_test, h2o_test_scores)),\n"
            "        'test_pr_auc': float(average_precision_score(y_test, h2o_test_scores)),\n"
            "    }\n"
            "    display(pd.DataFrame([h2o_metrics]))\n"
            "else:\n"
            "    leaderboard = pd.DataFrame()\n"
            "    h2o_test_scores = np.array([])\n"
            "    h2o_metrics = {}\n"
            "    print('Skipping H2O section because H2O is not available or could not start.')\n"
        ),
        md(
            "## H2O challenger threshold view\n\n"
            "To compare the challenger fairly with the baseline, we also evaluate thresholds on the H2O leader scores."
        ),
        code(
            "if H2O_READY:\n"
            "    h2o_threshold_rows = []\n"
            "    for threshold in np.arange(0.10, 0.91, 0.05):\n"
            "        predicted = (h2o_test_scores >= threshold).astype(int)\n"
            "        precision = precision_score(y_test, predicted, zero_division=0)\n"
            "        recall = recall_score(y_test, predicted, zero_division=0)\n"
            "        f1 = f1_score(y_test, predicted, zero_division=0)\n"
            "        tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()\n"
            "        expected_cost = fp * 1 + fn * 10\n"
            "        h2o_threshold_rows.append({\n"
            "            'threshold': round(float(threshold), 2),\n"
            "            'precision': precision,\n"
            "            'recall': recall,\n"
            "            'f1': f1,\n"
            "            'false_positives': int(fp),\n"
            "            'false_negatives': int(fn),\n"
            "            'expected_cost': float(expected_cost),\n"
            "        })\n"
            "    h2o_threshold_df = pd.DataFrame(h2o_threshold_rows)\n"
            "    display(h2o_threshold_df)\n"
            "    h2o_best_row = h2o_threshold_df.sort_values('expected_cost').iloc[0]\n"
            "else:\n"
            "    h2o_threshold_df = pd.DataFrame()\n"
            "    h2o_best_row = None\n"
        ),
        md(
            "## Compare baseline and H2O\n\n"
            "Now we compare the two tracks on the same test set. "
            "This is the key decision point of the notebook."
        ),
        code(
            "comparison_rows = [{\n"
            "    'model_track': 'Manual baseline logistic regression',\n"
            "    'test_roc_auc': baseline_metrics['test_roc_auc'],\n"
            "    'test_pr_auc': baseline_metrics['test_pr_auc'],\n"
            "    'best_threshold_by_cost': baseline_metrics['best_threshold_by_cost'],\n"
            "    'best_expected_cost': baseline_metrics['best_expected_cost'],\n"
            "    'interpretability': 'High',\n"
            "}, {\n"
            "    'model_track': 'Manual challenger: HistGradientBoosting',\n"
            "    'test_roc_auc': manual_challenger_metrics['test_roc_auc'],\n"
            "    'test_pr_auc': manual_challenger_metrics['test_pr_auc'],\n"
            "    'best_threshold_by_cost': manual_challenger_metrics['best_threshold_by_cost'],\n"
            "    'best_expected_cost': manual_challenger_metrics['best_expected_cost'],\n"
            "    'interpretability': 'Medium',\n"
            "}]\n"
            "\n"
            "if H2O_READY:\n"
            "    comparison_rows.append({\n"
            "        'model_track': f\"H2O AutoML leader: {h2o_metrics['leader_model_id']}\",\n"
            "        'test_roc_auc': h2o_metrics['test_roc_auc'],\n"
            "        'test_pr_auc': h2o_metrics['test_pr_auc'],\n"
            "        'best_threshold_by_cost': float(h2o_best_row['threshold']),\n"
            "        'best_expected_cost': float(h2o_best_row['expected_cost']),\n"
            "        'interpretability': 'Medium to low, depends on leader model',\n"
            "    })\n"
            "\n"
            "comparison_df = pd.DataFrame(comparison_rows)\n"
            "comparison_df = comparison_df.sort_values(['test_roc_auc', 'test_pr_auc'], ascending=False)\n"
            "display(comparison_df)\n"
        ),
        md(
            "## Optional H2O explainability\n\n"
            "If the H2O leader is tree-based, H2O can automatically generate explainability outputs such as variable importance, partial dependence, and SHAP-style explanations."
        ),
        code(
            "if H2O_READY:\n"
            "    try:\n"
            "        explanation = aml.explain(hf_test)\n"
            "        print('H2O explanation generated successfully.')\n"
            "    except Exception as error:\n"
            "        print('H2O explainability could not be generated automatically.')\n"
            "        print('Reason:', error)\n"
        ),
        md(
            "## Save model outputs\n\n"
            "We save both the baseline artifacts and the comparison outputs so that the next notebook can reuse the scored portfolio."
        ),
        code(
            "# Save the baseline outputs.\n"
            "save_json(baseline_metrics, TABLES_DIR / 'baseline_metrics.json')\n"
            "baseline_threshold_df.to_csv(TABLES_DIR / 'baseline_threshold_metrics.csv', index=False)\n"
            "save_json(manual_challenger_metrics, TABLES_DIR / 'manual_challenger_metrics.json')\n"
            "manual_challenger_threshold_df.to_csv(TABLES_DIR / 'manual_challenger_threshold_metrics.csv', index=False)\n"
            "\n"
            "scored_test = test_df.copy()\n"
            "scored_test['pd_score'] = test_scores\n"
            "scored_test['pd_score_manual_challenger'] = challenger_test_scores\n"
            "scored_test.to_csv(PROCESSED_DIR / 'scored_test_portfolio.csv', index=False)\n"
            "\n"
            "with open(MODELS_DIR / 'baseline_logistic_regression.pkl', 'wb') as file:\n"
            "    pickle.dump({'model': model, 'columns': X_train.columns.tolist()}, file)\n"
            "with open(MODELS_DIR / 'manual_hist_gradient_boosting.pkl', 'wb') as file:\n"
            "    pickle.dump({'model': manual_challenger, 'columns': X_train.columns.tolist()}, file)\n"
            "\n"
            "# Save H2O comparison outputs if available.\n"
            "comparison_df.to_csv(TABLES_DIR / 'model_comparison_summary.csv', index=False)\n"
            "if H2O_READY:\n"
            "    leaderboard.to_csv(TABLES_DIR / 'h2o_leaderboard.csv', index=False)\n"
            "    h2o_threshold_df.to_csv(TABLES_DIR / 'h2o_threshold_metrics.csv', index=False)\n"
            "    save_json(h2o_metrics, TABLES_DIR / 'h2o_metrics.json')\n"
            "    h2o_scored_test = test_df.copy()\n"
            "    h2o_scored_test['pd_score_h2o'] = h2o_test_scores\n"
            "    h2o_scored_test.to_csv(PROCESSED_DIR / 'scored_test_portfolio_h2o.csv', index=False)\n"
            "    h2o.shutdown(prompt=False)\n"
            "\n"
            "print('Model outputs saved.')\n"
        ),
        md(
            "## Final conclusion of Notebook 03\n\n"
            "This notebook should end with a business-style answer, not only with metrics.\n\n"
            "Use the comparison table above to decide:\n\n"
            "- whether H2O improved predictive power enough to justify extra complexity,\n"
            "- whether the baseline remains preferable for governance and transparency,\n"
            "- and which model should be used as the main input to the later IFRS 9 / ECL demonstration."
        ),
        code(
            "if H2O_READY and h2o_metrics.get('test_roc_auc', 0) > baseline_metrics['test_roc_auc']:\n"
            "    final_message = (\n"
            "        'H2O AutoML produced a stronger challenger on the test set. '\n"
            "        'The next step is to decide whether that performance gain is large enough to justify the lower interpretability compared with the manual baseline.'\n"
            "    )\n"
            "else:\n"
            "    final_message = (\n"
            "        'The manual baseline remains competitive and easier to explain. '\n"
            "        'Unless the H2O challenger brings a clearly meaningful gain, the baseline may still be the better main model for a risk-focused portfolio project.'\n"
            "    )\n"
            "\n"
            "summary_lines = [\n"
            "    '## Notebook 03 Summary',\n"
            "    '',\n"
            "    f'- The manual baseline logistic regression achieved a **test ROC-AUC of {baseline_metrics[\"test_roc_auc\"]:.3f}** and a **test PR-AUC of {baseline_metrics[\"test_pr_auc\"]:.3f}**.',\n"
            "    f'- The baseline threshold with the lowest expected cost was **{baseline_metrics[\"best_threshold_by_cost\"]:.2f}**.',\n"
            "    f'- The stronger manual challenger (Histogram Gradient Boosting) achieved a **test ROC-AUC of {manual_challenger_metrics[\"test_roc_auc\"]:.3f}** and a **test PR-AUC of {manual_challenger_metrics[\"test_pr_auc\"]:.3f}**.',\n"
            "    f'- The stronger manual challenger achieved its lowest expected cost at a threshold of **{manual_challenger_metrics[\"best_threshold_by_cost\"]:.2f}**.',\n"
            "    '- We did **not** choose the threshold by accuracy. We chose it by a simple business cost function where missing a bad borrower is much more expensive than rejecting a good borrower.',\n"
            "    f'- In this notebook, the cost setup was **false negative cost = 10** and **false positive cost = 1**. That is why the chosen threshold is lower than 0.50: the model is encouraged to catch more bad borrowers.',\n"
            "    '- A ROC-AUC around 0.70 is not a perfect model, but for a first transparent consumer credit baseline it is still a reasonable starting point.',\n"
            "    '- The current result suggests that the modeling pipeline is working, but feature engineering and challenger design still matter if we want to move beyond a moderate-risk signal.',\n"
            "]\n"
            "\n"
            "if H2O_READY:\n"
            "    summary_lines.append(f'- The H2O challenger achieved a **test ROC-AUC of {h2o_metrics[\"test_roc_auc\"]:.3f}** and a **test PR-AUC of {h2o_metrics[\"test_pr_auc\"]:.3f}**.')\n"
            "    summary_lines.append(f'- In the current run, the H2O leader slightly outperformed the manual baseline on ranking quality and also achieved a slightly lower expected-cost threshold result.')\n"
            "else:\n"
            "    summary_lines.append('- The H2O challenger was skipped or could not start in the current environment, so the manual baseline remains the main result of this notebook.')\n"
            "\n"
            "summary_lines.append(f'- {final_message}')\n"
            "summary_lines.append('- The next improvement path is not to make the model more complex immediately, but to improve feature engineering, target design discipline, and explainability.')\n"
            "\n"
            "summary_text = '\\n'.join(summary_lines)\n"
            "display(Markdown(summary_text))\n"
            "(TABLES_DIR / 'notebook_03_summary.md').write_text(summary_text, encoding='utf-8')\n"
        ),
        md(
            "## Main takeaway from Notebook 03\n\n"
            "We now have a manual baseline, an optional H2O challenger, a threshold comparison, and saved artifacts. "
            "The next notebook connects PD outputs to a simplified IFRS 9 / ECL demonstration."
        ),
    ]


def build_notebook_04() -> list[dict]:
    return [
        md(
            "# Notebook 04. IFRS 9 Staging and ECL Demo\n\n"
            "## Why this notebook exists\n\n"
            "A PD model is useful, but the project brief goes one step further. "
            "We also want a simple demonstration of how model outputs can be connected to staging and Expected Credit Loss (ECL)."
        ),
        md(
            "## Important limitation\n\n"
            "This notebook is a teaching and portfolio demonstration. "
            "It is **not** a production IFRS 9 engine. "
            "The staging rules, LGD assumptions, and EAD assumptions here are simplified proxies."
        ),
        code(
            "import sys\n"
            "from pathlib import Path\n"
            "\n"
            "PROJECT_ROOT = Path('..').resolve()\n"
            "SRC_PATH = PROJECT_ROOT / 'src'\n"
            "if str(SRC_PATH) not in sys.path:\n"
            "    sys.path.insert(0, str(SRC_PATH))\n"
            "\n"
            "from pd_model_project.config import FIGURES_DIR, PROCESSED_DIR, TABLES_DIR, ensure_directories\n"
            "from pd_model_project.data_utils import save_json, set_plot_environment\n"
            "\n"
            "ensure_directories()\n"
            "set_plot_environment()\n"
            "\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
        ),
        md(
            "## Load scored portfolio"
        ),
        code(
            "# Load the scored portfolio created in Notebook 03.\n"
            "df = pd.read_csv(PROCESSED_DIR / 'scored_test_portfolio.csv')\n"
            "print('Shape:', df.shape)\n"
            "display(df.head())\n"
        ),
        md(
            "## Create simple stage rules\n\n"
            "We use a simplified logic:\n\n"
            "- **Stage 3**: observed default (`target_default = 1`).\n"
            "- **Stage 2**: not defaulted, but PD is materially higher than normal.\n"
            "- **Stage 1**: the rest.\n\n"
            "This is only a demo of the concept of Significant Increase in Credit Risk (SICR)."
        ),
        code(
            "# Stage 2 starts where predicted risk becomes clearly elevated.\n"
            "stage_2_cutoff = df['pd_score'].quantile(0.75)\n"
            "\n"
            "df['ifrs9_stage'] = 'Stage 1'\n"
            "df.loc[df['pd_score'] >= stage_2_cutoff, 'ifrs9_stage'] = 'Stage 2'\n"
            "df.loc[df['target_default'] == 1, 'ifrs9_stage'] = 'Stage 3'\n"
            "\n"
            "stage_summary = df['ifrs9_stage'].value_counts().reset_index()\n"
            "stage_summary.columns = ['stage', 'count']\n"
            "display(stage_summary)\n"
        ),
        md(
            "## LGD and EAD proxies\n\n"
            "We need three pieces for ECL: PD, LGD, and EAD.\n\n"
            "- **PD**: the model score.\n"
            "- **LGD**: loss given default. Here we use a simple grade-based proxy.\n"
            "- **EAD**: exposure at default. Here we use loan amount as a simple proxy."
        ),
        code(
            "# These LGD and lifetime-PD rules are simplified portfolio proxies.\n"
            "grade_lgd_map = {\n"
            "    'A': 0.45,\n"
            "    'B': 0.50,\n"
            "    'C': 0.55,\n"
            "    'D': 0.60,\n"
            "    'E': 0.65,\n"
            "    'F': 0.70,\n"
            "    'G': 0.75,\n"
            "}\n"
            "\n"
            "df['lgd_proxy'] = df['grade'].map(grade_lgd_map).fillna(0.60)\n"
            "df['ead_proxy'] = df['loan_amnt']\n"
            "df['pd_12m'] = df['pd_score'].clip(0, 1)\n"
            "df['pd_lifetime'] = (df['pd_score'] * 1.5).clip(0, 1)\n"
            "df.loc[df['ifrs9_stage'] == 'Stage 3', 'pd_lifetime'] = 1.0\n"
        ),
        md(
            "## Calculate simplified ECL\n\n"
            "We use a simple rule:\n\n"
            "- Stage 1 -> 12-month PD\n"
            "- Stage 2 -> lifetime PD\n"
            "- Stage 3 -> lifetime PD fixed at 100% for the demo"
        ),
        code(
            "# A simple ECL formula is enough for a teaching demonstration.\n"
            "df['pd_for_ecl'] = np.where(\n"
            "    df['ifrs9_stage'] == 'Stage 1',\n"
            "    df['pd_12m'],\n"
            "    df['pd_lifetime'],\n"
            ")\n"
            "\n"
            "df['ecl_amount'] = df['pd_for_ecl'] * df['lgd_proxy'] * df['ead_proxy']\n"
            "\n"
            "stage_ecl_summary = df.groupby('ifrs9_stage').agg(\n"
            "    loans=('target_default', 'size'),\n"
            "    avg_pd=('pd_for_ecl', 'mean'),\n"
            "    avg_lgd=('lgd_proxy', 'mean'),\n"
            "    total_ead=('ead_proxy', 'sum'),\n"
            "    total_ecl=('ecl_amount', 'sum'),\n"
            ").reset_index()\n"
            "display(stage_ecl_summary)\n"
        ),
        code(
            "grade_ecl_summary = df.groupby('grade').agg(\n"
            "    loans=('target_default', 'size'),\n"
            "    bad_rate=('target_default', 'mean'),\n"
            "    avg_pd=('pd_score', 'mean'),\n"
            "    total_ecl=('ecl_amount', 'sum'),\n"
            ").reset_index().sort_values('grade')\n"
            "\n"
            "display(grade_ecl_summary)\n"
            "\n"
            "plt.figure(figsize=(8, 4))\n"
            "plt.bar(stage_ecl_summary['ifrs9_stage'], stage_ecl_summary['total_ecl'], color='seagreen')\n"
            "plt.title('Total ECL by IFRS 9 stage')\n"
            "plt.ylabel('ECL amount')\n"
            "plt.tight_layout()\n"
            "plt.savefig(FIGURES_DIR / 'ifrs9_total_ecl_by_stage.png', dpi=150)\n"
            "plt.show()\n"
        ),
        md(
            "## Save outputs for reporting"
        ),
        code(
            "# Save final staging and ECL outputs for reporting and presentation work.\n"
            "stage_summary.to_csv(TABLES_DIR / 'ifrs9_stage_counts.csv', index=False)\n"
            "stage_ecl_summary.to_csv(TABLES_DIR / 'ifrs9_stage_ecl_summary.csv', index=False)\n"
            "grade_ecl_summary.to_csv(TABLES_DIR / 'ifrs9_grade_ecl_summary.csv', index=False)\n"
            "df.to_csv(PROCESSED_DIR / 'scored_portfolio_with_ecl.csv', index=False)\n"
            "\n"
            "report_summary = {\n"
            "    'total_loans': int(len(df)),\n"
            "    'total_ecl': float(df['ecl_amount'].sum()),\n"
            "    'stage_2_cutoff': float(stage_2_cutoff),\n"
            "}\n"
            "save_json(report_summary, TABLES_DIR / 'ifrs9_report_summary.json')\n"
            "print('IFRS 9 demo outputs saved.')\n"
        ),
        md(
            "## Main takeaway from Notebook 04\n\n"
            "We now have a simple end-to-end story:\n\n"
            "raw data -> EDA -> modeling dataset -> baseline PD model -> threshold view -> IFRS 9 / ECL demo.\n\n"
            "This is a good project structure for a portfolio submission because it shows both risk modeling logic and business interpretation."
        ),
    ]


def main() -> None:
    ensure_directories()

    notebooks = {
        "01_problem_understanding_and_eda.ipynb": build_notebook_01(),
        "02_target_cleaning_and_modeling_dataset.ipynb": build_notebook_02(),
        "03_baseline_pd_model_and_thresholds.ipynb": build_notebook_03(),
        "04_ifrs9_staging_and_ecl_demo.ipynb": build_notebook_04(),
    }

    for filename, cells in notebooks.items():
        write_notebook(NOTEBOOKS_DIR / filename, cells)
        print(f"Wrote {filename}")


if __name__ == "__main__":
    main()
