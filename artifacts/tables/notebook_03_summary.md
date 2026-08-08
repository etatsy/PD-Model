## Notebook 03 Summary

- The manual baseline logistic regression achieved a **test ROC-AUC of 0.703** and a **test PR-AUC of 0.368**.
- The baseline threshold with the lowest expected cost was **0.25**.
- The stronger manual challenger (Histogram Gradient Boosting) achieved a **test ROC-AUC of 0.710** and a **test PR-AUC of 0.380**.
- The stronger manual challenger achieved its lowest expected cost at a threshold of **0.30**.
- We did **not** choose the threshold by accuracy. We chose it by a simple business cost function where missing a bad borrower is much more expensive than rejecting a good borrower.
- In this notebook, the cost setup was **false negative cost = 10** and **false positive cost = 1**. That is why the chosen threshold is lower than 0.50: the model is encouraged to catch more bad borrowers.
- A ROC-AUC around 0.70 is not a perfect model, but for a first transparent consumer credit baseline it is still a reasonable starting point.
- The current result suggests that the modeling pipeline is working, but feature engineering and challenger design still matter if we want to move beyond a moderate-risk signal.
- The H2O challenger achieved a **test ROC-AUC of 0.715** and a **test PR-AUC of 0.387**.
- In the current run, the H2O leader slightly outperformed the manual baseline on ranking quality and also achieved a slightly lower expected-cost threshold result.
- H2O AutoML produced a stronger challenger on the test set. The next step is to decide whether that performance gain is large enough to justify the lower interpretability compared with the manual baseline.
- The next improvement path is not to make the model more complex immediately, but to improve feature engineering, target design discipline, and explainability.