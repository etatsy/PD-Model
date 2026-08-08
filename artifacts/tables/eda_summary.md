## EDA Summary

- The raw file contains about **2,260,701** loans and **152** columns.
- In the EDA sample, **119,004** loans have final outcomes that can be used for a first PD target, while unresolved statuses such as `Current` are excluded from the first training target.
- The bad rate among final outcomes is **19.79%**.
- The first important conclusion is that the dataset must be split conceptually into origination-time variables and post-origination variables. Only origination-time variables should enter the first PD model.
- The strongest simple segment signal is **grade**: bad rate rises from about **6.02%** in grade A to **47.72%** in grade G. This suggests that grade and sub_grade are strong candidate features for the baseline model.
- **60-month loans** are materially riskier than **36-month loans** in this sample, so `term` looks like an important credit risk driver.
- The riskiest common loan purpose in the sample is **small_business** with a bad rate of about **29.25%**.
- Numeric variables show sensible risk patterns. Lower **FICO** bins have higher bad rates, while higher **DTI** bins and higher **interest rate** bins also look riskier.
- The most promising starter features after EDA are **grade**, **sub_grade**, **term**, **int_rate**, **fico_average**, **dti**, **annual_inc**, **revol_util**, **purpose**, and **home_ownership**.
- The raw file includes many columns with heavy missingness, so the full 151-column dataset should not go directly into a baseline model without cleaning.
- The next notebook should focus on leakage removal, target refinement, missing-value strategy, and creation of a compact modeling dataset for modeling.