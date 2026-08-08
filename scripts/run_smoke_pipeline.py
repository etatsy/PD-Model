import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pd_model_project.config import PROCESSED_DIR, RANDOM_STATE, TABLES_DIR, ensure_directories
from pd_model_project.data_utils import build_modeling_dataset, load_dataset, save_json

ensure_directories()

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def main() -> None:
    # A small sample is enough for a smoke run.
    raw_df = load_dataset(use_full_data=False, sample_size=20_000)
    modeling_df = build_modeling_dataset(raw_df)

    # Drop rows without target just in case.
    modeling_df = modeling_df.dropna(subset=["target_default"]).copy()

    # Keep only columns that are easy to use in a fast smoke test.
    numeric_columns = modeling_df.select_dtypes(include=["number"]).columns.tolist()
    numeric_columns = [column for column in numeric_columns if column != "target_default"]

    test_df = modeling_df[numeric_columns + ["target_default"]].copy()

    for column in numeric_columns:
        test_df[column] = test_df[column].fillna(test_df[column].median())

    random_mask = np.random.RandomState(RANDOM_STATE).rand(len(test_df)) < 0.8
    train_df = test_df[random_mask].copy()
    holdout_df = test_df[~random_mask].copy()

    for column in numeric_columns:
        lower_bound = train_df[column].quantile(0.01)
        upper_bound = train_df[column].quantile(0.99)
        train_df[column] = train_df[column].clip(lower=lower_bound, upper=upper_bound)
        holdout_df[column] = holdout_df[column].clip(lower=lower_bound, upper=upper_bound)

    for column in numeric_columns:
        mean_value = train_df[column].mean()
        std_value = train_df[column].std()
        if pd.notna(std_value) and std_value > 0:
            train_df[column] = (train_df[column] - mean_value) / std_value
            holdout_df[column] = (holdout_df[column] - mean_value) / std_value

    X_train = train_df.drop(columns=["target_default"])
    y_train = train_df["target_default"]
    X_holdout = holdout_df.drop(columns=["target_default"])
    y_holdout = holdout_df["target_default"]

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="liblinear",
    )
    model.fit(X_train, y_train)
    holdout_scores = model.predict_proba(X_holdout)[:, 1]

    metrics = {
        "sample_rows_loaded": int(len(raw_df)),
        "modeling_rows_used": int(len(test_df)),
        "holdout_roc_auc": float(roc_auc_score(y_holdout, holdout_scores)),
    }

    save_json(metrics, TABLES_DIR / "smoke_pipeline_metrics.json")
    modeling_df.head(200).to_csv(PROCESSED_DIR / "smoke_modeling_preview.csv", index=False)
    print("Smoke pipeline finished successfully.")
    print(metrics)


if __name__ == "__main__":
    main()
