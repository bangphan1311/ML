import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "Task1" / "task1_Toan" / "train.csv"
TEST_PATH = PROJECT_ROOT / "Task1" / "task1_Toan" / "test.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "lightgbm_depth_sweep"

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
    labels = train[TARGET].astype("int8")
    fold_values = sorted(train[FOLD_COLUMN].unique())
    if len(fold_values) < 2:
        raise ValueError("At least two existing folds are required.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Train rows={len(train):,}; test rows={len(test):,}; folds={fold_values}")
    print(
        f"LightGBM max_depths={MAX_DEPTHS}; num_leaves=31; "
        f"early stopping={EARLY_STOPPING_ROUNDS}"
    )

    for max_depth in MAX_DEPTHS:
        depth_dir = OUTPUT_DIR / f"max_depth_{max_depth}"
        depth_dir.mkdir(parents=True, exist_ok=True)
        oof_predictions = np.full(len(train), np.nan, dtype=np.float64)
        test_predictions = np.zeros(len(test), dtype=np.float64)
        metric_rows = []

        for fold_number, fold_value in enumerate(fold_values):
            started = time.time()
            valid_mask = train[FOLD_COLUMN] == fold_value
            outer_train = train.loc[~valid_mask]
            outer_valid = train.loc[valid_mask]
            if outer_train.empty or outer_valid.empty:
                raise ValueError(
                    f"Fold {fold_value!r} has an empty train/validation partition."
                )

            X_train = prepare_features(outer_train, outer_train, feature_columns)
            X_valid = prepare_features(outer_train, outer_valid, feature_columns)
            X_test = prepare_features(outer_train, test, feature_columns)
            y_train = labels.loc[outer_train.index]
            y_valid = labels.loc[outer_valid.index]
            fold_seed = SEED + fold_number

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
            oof_predictions[valid_mask.to_numpy()] = valid_probability
            test_predictions += test_probability / len(fold_values)

            metric_rows.append(
                {
                    "fold": str(fold_value),
                    "train_rows": len(outer_train),
                    "valid_rows": len(outer_valid),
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
                f"ROC-AUC={metric_rows[-1]['roc_auc']:.6f}, "
                f"AP={metric_rows[-1]['average_precision']:.6f}, "
                f"elapsed={time.time() - started:.1f}s"
            )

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
