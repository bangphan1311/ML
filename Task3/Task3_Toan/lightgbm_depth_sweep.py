import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from depth_sweep_features import (
    build_fold_features,
    build_global_frequency_features,
    build_gpt2_token_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "Task1" / "task1_Toan" / "train.csv"
TEST_PATH = PROJECT_ROOT / "Task1" / "task1_Toan" / "test.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "lightgbm_depth_sweep_engineered"

TARGET = "is_fraud"
ID_COLUMN = "id"
FOLD_COLUMN = "fold"
CAT_COLUMNS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
MAX_DEPTHS = [3, 4, 5, 6, 7]
SEED = 42
EARLY_STOPPING_ROUNDS = 200
MODEL_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "n_jobs": -1,
    "verbosity": -1,
}


def prepare_features(outer_train, frame, feature_columns):
    features = frame[feature_columns].copy()
    for column in CAT_COLUMNS:
        train_values = outer_train[column].astype("string").fillna("__MISSING__")
        categories = pd.Index(train_values.unique())
        if "__MISSING__" not in categories:
            categories = categories.append(pd.Index(["__MISSING__"]))
        values = features[column].astype("string").fillna("__MISSING__")
        features[column] = pd.Categorical(values, categories=categories)
    return features


def validate_data(train, test):
    if FOLD_COLUMN not in train.columns or train[FOLD_COLUMN].isna().any():
        raise ValueError(f"Training data must contain non-missing {FOLD_COLUMN!r}.")
    if TARGET not in train.columns or ID_COLUMN not in train.columns:
        raise ValueError(f"Training data must contain {TARGET!r} and {ID_COLUMN!r}.")
    if ID_COLUMN not in test.columns:
        raise ValueError(f"Test data must contain {ID_COLUMN!r}.")

    missing_cats = sorted(
        set(CAT_COLUMNS).difference(train.columns)
        | set(CAT_COLUMNS).difference(test.columns)
    )
    if missing_cats:
        raise ValueError(f"Missing categorical columns: {missing_cats}")

    feature_columns = [
        column for column in train.columns if column not in {ID_COLUMN, TARGET, FOLD_COLUMN}
    ]
    missing_features = sorted(set(feature_columns).difference(test.columns))
    if missing_features:
        raise ValueError(f"Test data is missing model features: {missing_features}")
    return feature_columns


def main():
    if not TRAIN_PATH.is_file() or not TEST_PATH.is_file():
        raise FileNotFoundError(f"Expected train.csv and test.csv under {TRAIN_PATH.parent}.")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    feature_columns = validate_data(train, test)
    labels = train[TARGET].astype("int8").to_numpy()
    fold_values = sorted(train[FOLD_COLUMN].unique())
    if len(fold_values) < 2:
        raise ValueError("At least two existing folds are required.")

    token_features, token_train_rows = build_gpt2_token_features(
        TRAIN_PATH, TEST_PATH
    )
    if token_train_rows != len(train):
        raise RuntimeError("GPT-2 token data does not align with train.csv.")
    frequency_features, test_offset = build_global_frequency_features(
        train, test, feature_columns
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Train rows={len(train):,}; test rows={len(test):,}; folds={fold_values}")
    print(
        f"LightGBM max_depths={MAX_DEPTHS}; num_leaves=31; "
        f"early stopping={EARLY_STOPPING_ROUNDS}"
    )
    print("Building exact/digit/GPT-2, frequency, nested target, and group features.")
    results = {
        max_depth: {
            "oof": np.full(len(train), np.nan, dtype=np.float64),
            "test": np.zeros(len(test), dtype=np.float64),
            "metrics": [],
        }
        for max_depth in MAX_DEPTHS
    }

    for fold_number, fold_value in enumerate(fold_values):
        started = time.time()
        valid_mask = train[FOLD_COLUMN].to_numpy() == fold_value
        train_indices = np.flatnonzero(~valid_mask)
        valid_indices = np.flatnonzero(valid_mask)
        if not len(train_indices) or not len(valid_indices):
            raise ValueError(
                f"Fold {fold_value!r} has an empty train/validation partition."
            )

        X_train, X_valid, X_test = build_fold_features(
            train=train,
            test=test,
            labels=labels,
            train_indices=train_indices,
            valid_indices=valid_indices,
            feature_columns=feature_columns,
            categorical_columns=CAT_COLUMNS,
            token_features=token_features,
            frequency_features=frequency_features,
            test_offset=test_offset,
        )
        model_feature_columns = list(X_train.columns)
        X_train = prepare_features(X_train, X_train, model_feature_columns)
        X_valid = prepare_features(X_train, X_valid, model_feature_columns)
        X_test = prepare_features(X_train, X_test, model_feature_columns)
        y_train = labels[train_indices]
        y_valid = labels[valid_indices]
        fold_seed = SEED + fold_number

        for max_depth in MAX_DEPTHS:
            depth_started = time.time()
            model = lgb.LGBMClassifier(
                **MODEL_PARAMS,
                max_depth=max_depth,
                random_state=fold_seed,
            )
            model.fit(
                X_train,
                y_train,
                categorical_feature=CAT_COLUMNS,
                eval_set=[(X_valid, y_valid)],
                eval_metric="auc",
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=EARLY_STOPPING_ROUNDS,
                        verbose=False,
                    )
                ],
            )
            valid_probability = model.predict_proba(X_valid)[:, 1]
            test_probability = model.predict_proba(X_test)[:, 1]
            results[max_depth]["oof"][valid_indices] = valid_probability
            results[max_depth]["test"] += test_probability / len(fold_values)

            results[max_depth]["metrics"].append(
                {
                    "fold": str(fold_value),
                    "train_rows": len(train_indices),
                    "valid_rows": len(valid_indices),
                    "roc_auc": roc_auc_score(y_valid, valid_probability),
                    "average_precision": average_precision_score(
                        y_valid, valid_probability
                    ),
                    "best_iteration": int(
                        model.best_iteration_ or MODEL_PARAMS["n_estimators"]
                    ),
                }
            )
            del model
            print(
                f"max_depth={max_depth}, fold={fold_value}: "
                f"ROC-AUC={results[max_depth]['metrics'][-1]['roc_auc']:.6f}, "
                f"AP={results[max_depth]['metrics'][-1]['average_precision']:.6f}, "
                f"elapsed={time.time() - depth_started:.1f}s"
            )

        del X_train, X_valid, X_test
        print(f"Completed fold={fold_value} feature preparation in {time.time() - started:.1f}s")

    for max_depth in MAX_DEPTHS:
        depth_dir = OUTPUT_DIR / f"max_depth_{max_depth}"
        depth_dir.mkdir(parents=True, exist_ok=True)
        oof_predictions = results[max_depth]["oof"]
        test_predictions = results[max_depth]["test"]
        metric_rows = results[max_depth]["metrics"]
        if np.isnan(oof_predictions).any():
            raise RuntimeError(
                f"max_depth={max_depth} is missing one or more OOF predictions."
            )
        metric_rows.append(
            {
                "fold": "OOF",
                "train_rows": len(train),
                "valid_rows": len(train),
                "roc_auc": roc_auc_score(labels, oof_predictions),
                "average_precision": average_precision_score(labels, oof_predictions),
                "best_iteration": np.nan,
            }
        )
        pd.DataFrame(metric_rows).to_csv(depth_dir / "metrics.csv", index=False)
        pd.DataFrame(
            {ID_COLUMN: test[ID_COLUMN], TARGET: test_predictions}
        ).to_csv(depth_dir / "submission.csv", index=False)
        print(f"Saved max_depth={max_depth} results to {depth_dir}")


if __name__ == "__main__":
    main()
