# Explainable Credit Risk PD Model

This repository contains an end-to-end portfolio project for **credit risk modeling** based on the Lending Club dataset. The goal is not only to predict whether a borrower may default, but also to explain the decision, connect the prediction to business cost, and show how model outputs can be translated into a simplified IFRS 9 Expected Credit Loss framework.

The project is written for a reader who may understand data science but may not know banking processes in detail. For that reason, the notebooks and this README use plain English, explain domain terms, and keep the workflow as sequential and reproducible as possible.

## Project goal

The business question is simple:

- A lender must decide whether a borrower is likely to repay or default.
- A wrong approval is usually more expensive than a wrong rejection.
- A useful credit model should support a real business decision, not only produce a score.

This project therefore has three linked goals:

1. Predict **Probability of Default (PD)** using both a simple baseline approach and a more bank-like modeling logic.
2. Explain the model output in a way that is understandable for a reviewer, manager, or regulator.
3. Convert PD into a simplified **Expected Credit Loss (ECL)** view using PD, LGD, and EAD proxies.

## Why this project matters

Many machine learning credit projects stop at a classification metric such as accuracy or ROC-AUC. In practice, that is not enough. A credit risk team usually needs:

- a transparent target definition,
- protection against data leakage,
- a threshold that reflects the cost of mistakes,
- segment-level insights,
- and a business interpretation of model outputs.

This repository is built to show that full chain, from raw data to business interpretation.

## Dataset

- Source: Lending Club accepted loans, 2007-2018
- Kaggle page: <https://www.kaggle.com/datasets/wordsforthewise/lending-club>
- Main file used in this repository: `accepted_2007_to_2018Q4.csv`
- Local raw file size: about `1.6 GB`
- Total rows: `2,260,701`
- Total columns: `151`

Why this dataset was chosen:

- it contains a large number of loans,
- it has origination variables, bureau-style variables, and later performance fields,
- it includes a time dimension (`issue_d`, payment dates, loan status evolution),
- it is suitable for both a first PD model and a simplified staging / ECL demonstration.

## What the project tries to answer

The core analytical questions are:

1. Which borrowers look riskier at the time of loan origination?
2. Which features are the most useful for a first explainable PD model?
3. How imbalanced is the default target?
4. Which business segments have higher observed bad rates?
5. What threshold minimizes expected error cost better than a naive `0.50` cutoff?
6. How can PD outputs be translated into a simple IFRS 9 style loss view?

## Target definition

For the first PD task, the project uses a **binary target**:

- `0` = good final outcome
- `1` = bad final outcome

In the current notebooks:

- `Fully Paid` is treated as a good outcome
- `Charged Off` and `Default` are treated as bad outcomes
- statuses such as `Current`, `Late`, and `In Grace Period` are not used as the first training target because they are not final outcomes

This is an important credit-risk decision. A model trained on unresolved statuses may learn a noisy or misleading definition of default.

## Key dataset facts discovered so far

- Final-outcome observations (`Fully Paid`, `Charged Off`, `Default`, and related policy statuses): `1,348,099`
- Approximate bad rate within final outcomes: `19.98%`
- The file contains both application-time fields and post-origination performance fields
- Some variables are useful for origination-time PD modeling, while others are only known later and must be excluded from the model

## Methodology

The project follows a sequential structure close to a real risk analytics workflow.

### 1. Business framing

- Define the credit decision problem from a lender's point of view
- Make the asymmetric cost of errors explicit
- Choose evaluation metrics that reflect both model quality and business value

### 2. Exploratory data analysis

- Understand the raw dataset structure
- Measure target imbalance
- Study default rate by segment
- Review missing values and portfolio composition
- Explore key numeric relationships such as FICO, DTI, interest rate, and utilization

### 3. Feature engineering

- Create understandable risk features
- Build origination-time variables such as income-to-loan ratio and credit history length
- Add vintage features for later time-aware analysis

### 4. Leakage control

- Separate information known at loan origination from information observed later
- Exclude later payment, recovery, hardship, and settlement fields from the first PD model

### 5. Baseline modeling

- Train an interpretable baseline model
- Evaluate ROC-AUC and related metrics
- Compare thresholds instead of assuming that `0.50` is automatically correct

### 6. Explainability

- Keep the feature logic understandable
- Prepare the project for reason-code style explanations
- Show which variables appear to drive risk most strongly

### 7. Cost-sensitive threshold analysis

- Evaluate expected error cost under different cutoffs
- Show that the best business threshold may differ from the default classification threshold

### 8. IFRS 9 staging and ECL demonstration

- Use model outputs as inputs into a simplified Stage 1 / Stage 2 / Stage 3 view
- Apply proxy assumptions for LGD and EAD
- Aggregate expected loss by stage and segment

### 9. Final reporting layer

- Summarize the preferred PD model and its threshold choice
- Document which experiments improved performance and which did not
- Translate the final PD output into a simple portfolio ECL view

## Current notebook structure

The project is intentionally split into a small number of clear notebooks.

1. `notebooks/01_problem_understanding_and_eda.ipynb`  
   Business framing, dataset understanding, target introduction, and detailed EDA.

2. `notebooks/02_target_cleaning_and_modeling_dataset.ipynb`  
   Leakage explanation, target refinement, cleaning, feature preparation, and creation of a modeling dataset.

3. `notebooks/03_baseline_pd_model_and_thresholds.ipynb`  
   Baseline PD model, evaluation metrics, threshold analysis, and saved artifacts.

4. `notebooks/04_scorecard_feature_engineering_and_model_improvement.ipynb`  
   Scorecard-style feature engineering, IV screening, WoE transformation, and PD model improvement.

5. `notebooks/05_ifrs9_staging_and_ecl_demo.ipynb`  
   Simplified IFRS 9 staging and Expected Credit Loss demonstration.

## Current progress and intermediate findings

The project already has two completed analytical stages: the first EDA notebook and the modeling-dataset preparation notebook. Their main working conclusions are summarized here so that a reviewer can understand the project status without opening every notebook first.

### Notebook 01. EDA summary

- The raw file contains about `2,260,701` loans and more than `150` columns.
- In the EDA sample, `119,004` loans have final outcomes that can be used for a first PD target, while unresolved statuses such as `Current` are excluded from the first training target.
- The bad rate among final outcomes is about `19.79%`.
- The first important conclusion is that the dataset must be split conceptually into **origination-time variables** and **post-origination variables**. Only origination-time variables should enter the first PD model.
- The strongest simple segment signal is `grade`: bad rate rises from about `6.02%` in grade `A` to `47.72%` in grade `G`. This suggests that `grade` and `sub_grade` are strong candidate features for the baseline model.
- `60-month` loans are materially riskier than `36-month` loans, so `term` looks like an important credit risk driver.
- The riskiest common loan purpose in the current EDA sample is `small_business`, with a bad rate of about `29.25%`.
- Numeric variables show sensible risk patterns: lower `FICO` bins have higher bad rates, while higher `DTI` bins and higher `interest rate` bins also look riskier.
- The most promising starter features after EDA are `grade`, `sub_grade`, `term`, `int_rate`, `fico_average`, `dti`, `annual_inc`, `revol_util`, `purpose`, and `home_ownership`.
- The raw file includes many columns with heavy missingness, so the full dataset should not go directly into a baseline model without cleaning.
- The next notebook therefore focuses on leakage removal, target refinement, missing-value strategy, and creation of a compact modeling dataset.

### Notebook 02. Modeling dataset summary

- We started from a portfolio-wide EDA sample of `200,000` loans.
- We kept only loans with a known final outcome, because unresolved statuses such as `Current` are not suitable for the first PD target.
- We explicitly excluded leakage columns, identifiers, and free-text fields to keep the first baseline realistic and interpretable.
- We created a starter modeling dataset with `119,004` rows and `40` predictor columns plus the target.
- The retained columns mostly describe loan terms, borrower profile, credit history, utilization, and a few simple engineered features.
- The modeling dataset is intentionally compact. This is a feature, not a weakness, because interpretability is one of the goals of the project.
- The next notebook uses this dataset to build a baseline PD model, evaluate predictive performance, and compare decision thresholds.

### Notebook 03. Current modeling iteration

The latest baseline modeling iteration was run on the improved starter dataset produced after feature engineering and compact feature selection.

- Current modeling dataset shape: `119,004` rows and `48` columns including the target.
- The most informative variables by the current IV ranking are `sub_grade`, `grade`, `int_rate`, `term`, `fico_average`, `income_to_loan_ratio`, `installment_to_income`, and `dti`.
- Updated manual baseline logistic regression:
  - test `ROC-AUC`: `0.709`
  - test `PR-AUC`: `0.377`
  - best threshold by expected cost: `0.25`
- Stronger manual challenger using Histogram Gradient Boosting:
  - test `ROC-AUC`: `0.710`
  - test `PR-AUC`: `0.380`
  - best threshold by expected cost: `0.30`
- The current improvement is real but still modest. This suggests that the next gains will likely come more from stronger feature engineering, scorecard-style binning, and target/split refinement than from changing the algorithm alone.
- The threshold is selected by **expected business cost**, not by accuracy. In the current setup, a false negative is treated as much more expensive than a false positive, so the preferred threshold is lower than `0.50`.

### Notebook 04. Scorecard-style experiment

The fourth notebook tested a more banking-style scorecard workflow using IV screening and WoE transformation.

- The scorecard-style setup did **not** improve performance over the earlier baseline.
- WoE logistic regression achieved a test `ROC-AUC` of `0.688` and test `PR-AUC` of `0.345`.
- The tree challenger on the same selected features achieved a test `ROC-AUC` of `0.695` and test `PR-AUC` of `0.354`.
- This was still a useful result because it showed that a more traditional banking representation was not automatically better for this dataset.
- The practical conclusion is that the project should keep the earlier stronger PD model as the main modeling input and treat Notebook 04 as a documented experiment.

### Notebook 05. IFRS 9 staging and ECL demo

The fifth notebook converts the preferred PD output into a simplified banking reporting layer.

- The notebook loads the scored portfolio from Notebook 03 rather than the weaker scorecard experiment from Notebook 04.
- It assigns simplified `Stage 1`, `Stage 2`, and `Stage 3` labels using PD-based rules.
- It uses a grade-based LGD proxy and loan amount as a simple EAD proxy.
- The final saved report summary shows:
  - total loans: `19,741`
  - total ECL: about `809.04`
  - Stage 2 cutoff: about `0.6029`
- The purpose of this notebook is not to claim regulatory IFRS 9 calibration, but to show the business logic of turning PD into portfolio loss view.

## Why the project starts with a sample

The raw file is large enough to slow down early notebook work. For that reason, the first EDA step uses a working sample of about `200,000` rows.

This is a practical choice because the sample is:

- large enough to show portfolio structure and class imbalance,
- small enough to run on a laptop,
- useful for iterative notebook development,
- easy to replace later with the full file once the workflow is stable.

The important point is that the sample is used for exploration, not to hide the scale of the original data.

## Repository structure

```text
.
|-- README.md
|-- project_brief.md
|-- requirements.txt
|-- notebooks/
|-- scripts/
|-- src/
|-- tests/
|-- data/
|   |-- interim/
|   `-- processed/
`-- artifacts/
    |-- figures/
    |-- models/
    `-- tables/
```

## Setup

Create a local environment and install the dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/generate_project_notebooks.py
.venv/bin/python scripts/check_project.py
```

Then open Jupyter or VS Code and run the notebooks from top to bottom.

If the notebook asks for a kernel, use the project environment rather than a global Python installation.

## Reproducibility rules

- The notebooks are written in English.
- Every major step starts with Markdown that explains what is being done and why it matters.
- Banking terms are explained in plain language inside the notebooks.
- Outputs are saved into `artifacts/` or `data/processed/`.
- The code is intentionally simple and readable, even when a shorter or more advanced syntax exists.
- The project uses a fixed random seed where sampling or splitting is needed.

## Main outputs

The repository is expected to produce:

- reproducible notebooks,
- saved figures and summary tables,
- a modeling dataset,
- baseline model artifacts,
- threshold comparison outputs,
- a documented scorecard experiment that did not beat the baseline,
- a final IFRS 9 style staging and ECL demonstration,
- and a simplified ECL reporting layer.

This structure is meant to support later GitHub presentation, interview discussion, and slide preparation.

## Important modeling limitations

This project is a **methodological demonstration**, not a production bank model.

Important limitations should be stated clearly:

- The dataset does not contain official bank PD, LGD, or EAD labels.
- LGD and EAD are approximated through proxies.
- IFRS 9 staging logic is simplified for demonstration purposes.
- Macro-scenario adjustment is illustrative, not regulatory validated.
- Some statuses and behavioral fields are useful for portfolio interpretation, but not valid for an origination-time PD model.

## Why leakage matters here

For PD modeling, we must avoid **leakage**. Leakage means using information that became known only after the loan was issued, such as:

- later payment amounts,
- recoveries,
- hardship status,
- settlement information,
- and post-origination credit performance fields.

Those variables may make a model look very strong, but they would not be available at the time of the lending decision. A realistic PD model should use only information known at origination.

## Intended audience

This project is written for:

- hiring managers,
- data science reviewers,
- risk analytics leads,
- and technical readers who may not have a banking background

For that reason, the project aims to balance domain realism with accessibility.

## Glossary

- **PD (Probability of Default):** the estimated chance that a borrower will default within a chosen time horizon.
- **Default:** a bad credit outcome where the borrower does not repay as expected.
- **Bad rate:** the share of bad loans within a group.
- **FICO:** a credit score commonly used as a summary of borrower credit quality.
- **DTI (Debt-to-Income):** a measure of debt burden relative to income.
- **Utilization:** the share of revolving credit already used by the borrower.
- **Leakage:** information from the future that should not be used to train an origination-time model.
- **Scorecard:** a traditional bank-style credit model, often based on logistic regression and interpretable transformed features.
- **IFRS 9:** an accounting standard that requires expected credit loss estimation for financial assets.
- **ECL (Expected Credit Loss):** a simplified loss estimate that combines PD, LGD, and EAD.
- **LGD (Loss Given Default):** the share of exposure expected to be lost if default happens.
- **EAD (Exposure at Default):** the amount exposed at the time of default.
- **SICR (Significant Increase in Credit Risk):** the idea that a loan has become materially riskier since origination.
- **Stage 1 / 2 / 3:** simplified IFRS 9 categories used to distinguish performing, significantly deteriorated, and defaulted exposures.

## Related project file

The detailed working context for this repository is stored in [project_brief.md](</Users/egortatsiy/Desktop/Masterschool/PD Model /project_brief.md>). The README is intentionally shorter and easier to read, while the brief captures more detailed implementation intentions.
