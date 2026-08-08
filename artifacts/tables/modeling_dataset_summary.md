## Notebook 02 Summary

- We started from a portfolio-wide EDA sample of **200,000** loans.
- We kept only loans with a known final outcome, because unresolved statuses such as `Current` are not suitable for the first PD target.
- We explicitly excluded leakage columns, identifiers, and free-text fields to keep the first baseline realistic and interpretable.
- We created a starter modeling dataset with **119,004** rows and **47** predictor columns plus the target.
- The retained columns mostly describe loan terms, borrower profile, credit history, utilization, and a strengthened set of simple engineered features.
- We also calculated an initial Information Value ranking so that the next modeling step can focus on the more promising predictors.
- The modeling dataset is intentionally compact: this is a feature, not a weakness, because interpretability is one of the goals of the project.
- The next notebook will use this stronger dataset to build a better baseline PD model, test stronger challengers, and compare decision thresholds.