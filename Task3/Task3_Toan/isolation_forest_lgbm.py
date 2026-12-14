import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK3_DIR = PROJECT_ROOT / "Task3" / "Task3_Toan"
TRAIN_PATH = PROJECT_ROOT / "Task1" / "task1_Toan" / "train.csv"
TEST_PATH = PROJECT_ROOT / "Task1" / "task1_Toan" / "test.csv"
OUTPUT_DIR = TASK3_DIR / "isolation_forest_lgbm"
MODEL_DIR = OUTPUT_DIR / "models"

TARGET = "is_fraud"
ID_COLUMN = "id"
FOLD_COLUMN = "fold"
CAT_COLUMNS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
ANOMALY_COLUMN = "isolation_forest_score"
SEED = 42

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


def prepare_detector_frame(frame, feature_columns, numeric_columns):
    prepared = frame[feature_columns].copy()
    for column in numeric_columns:
        values = pd.to_numeric(prepared[column], errors="coerce")
        prepared[column] = values.replace([np.inf, -np.inf], np.nan)
    for column in CAT_COLUMNS:
        prepared[column] = (
            prepared[column].astype("string").fillna("__MISSING__").astype(str)
        )
    return prepared


def build_model_features(outer_train, outer_valid, test, feature_columns):
    frames = [
        outer_train[feature_columns].copy(),
        outer_valid[feature_columns].copy(),
        test[feature_columns].copy(),
    ]
    bool_columns = frames[0].select_dtypes(include="bool").columns.tolist()
    for frame in frames:
        for column in bool_columns:
            frame[column] = frame[column].astype("int8")
    for column in CAT_COLUMNS:
        train_values = frames[0][column].astype("string").fillna("__MISSING__")
        categories = pd.Index(train_values.unique())
        if "__MISSING__" not in categories:
            categories = categories.append(pd.Index(["__MISSING__"]))
        for frame in frames:
            values = frame[column].astype("string").fillna("__MISSING__")
            frame[column] = pd.Categorical(values, categories=categories)
    return frames


def fit_fold_anomaly_scores(outer_train, outer_valid, test, labels, feature_columns, seed):
    numeric_columns = [column for column in feature_columns if column not in CAT_COLUMNS]
    train_frame = prepare_detector_frame(outer_train, feature_columns, numeric_columns)
    valid_frame = prepare_detector_frame(outer_valid, feature_columns, numeric_columns)
    test_frame = prepare_detector_frame(test, feature_columns, numeric_columns)
    normal_frame = train_frame.loc[labels.loc[outer_train.index].to_numpy() == 0]
    if len(normal_frame) < 10:
        raise ValueError("At least 10 normal training rows are required for IsolationForest.")

    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLUMNS,
            ),
        ],
        sparse_threshold=1.0,
    )
    preprocessor.fit(normal_frame)
    normal_matrix = preprocessor.transform(normal_frame)
    detector = IsolationForest(
        n_estimators=200,
        max_samples=min(8192, len(normal_frame)),
        contamination="auto",
        n_jobs=-1,
        random_state=seed,
    )
    detector.fit(normal_matrix)

    def anomaly_score(frame):
        matrix = preprocessor.transform(frame)
        return (-detector.score_samples(matrix)).astype(np.float32)

    return (
        anomaly_score(train_frame),
        anomaly_score(valid_frame),
        anomaly_score(test_frame),
    )


def main():
    if not TRAIN_PATH.is_file() or not TEST_PATH.is_file():
        raise FileNotFoundError(f"Expected training and test files under {PROJECT_ROOT}.")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    if FOLD_COLUMN not in train.columns or train[FOLD_COLUMN].isna().any():
        raise ValueError(f"Training data must contain non-missing {FOLD_COLUMN!r}.")
    if TARGET not in train.columns or ID_COLUMN not in train.columns or ID_COLUMN not in test.columns:
        raise ValueError("Train/test data must contain the target and id columns.")
    missing_cats = sorted(
        set(CAT_COLUMNS).difference(train.columns)
        | set(CAT_COLUMNS).difference(test.columns)
    )
    if missing_cats:
        raise ValueError(f"Missing categorical columns: {missing_cats}")

    feature_columns = [
        column for column in train.columns if column not in {TARGET, ID_COLUMN, FOLD_COLUMN}
    ]
    missing_features = sorted(set(feature_columns).difference(test.columns))
    if missing_features:
        raise ValueError(f"Test data is missing model features: {missing_features}")

    labels = train[TARGET].astype("int8")
    fold_values = sorted(train[FOLD_COLUMN].unique())
    if len(fold_values) < 2:
        raise ValueError("At least two folds are required.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    oof_baseline = np.full(len(train), np.nan, dtype=np.float64)
    oof_isolation = np.full(len(train), np.nan, dtype=np.float64)
    oof_anomaly_score = np.full(len(train), np.nan, dtype=np.float32)
    test_baseline = np.zeros(len(test), dtype=np.float64)
    test_isolation = np.zeros(len(test), dtype=np.float64)
    test_anomaly_score = np.zeros(len(test), dtype=np.float64)
    metric_rows = []
    print(f"Train rows={len(train):,}; test rows={len(test):,}; folds={fold_values}")

    for fold_number, fold_value in enumerate(fold_values):
        started = time.time()
        valid_mask = train[FOLD_COLUMN] == fold_value
        outer_train = train.loc[~valid_mask]
        outer_valid = train.loc[valid_mask]
        if outer_train.empty or outer_valid.empty:
            raise ValueError(f"Fold {fold_value!r} has an empty train/validation partition.")

        X_train, X_valid, X_test = build_model_features(
            outer_train, outer_valid, test, feature_columns
        )
        y_train = labels.loc[outer_train.index]
        y_valid = labels.loc[outer_valid.index]
        fold_seed = SEED + fold_number
        train_score, valid_score, test_score = fit_fold_anomaly_scores(
            outer_train, outer_valid, test, labels, feature_columns, fold_seed
        )
        X_train_isolation = X_train.copy()
        X_valid_isolation = X_valid.copy()
        X_test_isolation = X_test.copy()
        X_train_isolation[ANOMALY_COLUMN] = train_score
        X_valid_isolation[ANOMALY_COLUMN] = valid_score
        X_test_isolation[ANOMALY_COLUMN] = test_score
        oof_anomaly_score[valid_mask.to_numpy()] = valid_score
        test_anomaly_score += test_score / len(fold_values)

        variants = (
            ("baseline", X_train, X_valid, X_test),
            (
                "baseline_plus_isolation_score",
                X_train_isolation,
                X_valid_isolation,
                X_test_isolation,
            ),
        )
        for variant, train_features, valid_features, test_features in variants:
            model = lgb.LGBMClassifier(
                **MODEL_PARAMS,
                random_state=fold_seed,
            )
            model.fit(
                train_features,
                y_train,
                categorical_feature=CAT_COLUMNS,
                eval_set=[(valid_features, y_valid)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False)],
            )
            valid_probability = model.predict_proba(valid_features)[:, 1]
            test_probability = model.predict_proba(test_features)[:, 1]
            if variant == "baseline":
                oof_baseline[valid_mask.to_numpy()] = valid_probability
                test_baseline += test_probability / len(fold_values)
            else:
                oof_isolation[valid_mask.to_numpy()] = valid_probability
                test_isolation += test_probability / len(fold_values)
            metric_rows.append(
                {
                    "variant": variant,
                    "fold": str(fold_value),
                    "train_rows": len(outer_train),
                    "valid_rows": len(outer_valid),
                    "roc_auc": roc_auc_score(y_valid, valid_probability),
                    "average_precision": average_precision_score(y_valid, valid_probability),
                    "best_iteration": int(
                        model.best_iteration_ or MODEL_PARAMS["n_estimators"]
                    ),
                }
            )
            model.booster_.save_model(
                str(MODEL_DIR / f"lightgbm_{variant}_fold_{fold_number}.txt")
            )
            del model

        print(
            f"Fold {fold_value}: baseline ROC-AUC={metric_rows[-2]['roc_auc']:.6f}, "
            f"IsolationForest ROC-AUC={metric_rows[-1]['roc_auc']:.6f}, "
            f"elapsed={time.time() - started:.1f}s"
        )

    if (
        np.isnan(oof_baseline).any()
        or np.isnan(oof_isolation).any()
        or np.isnan(oof_anomaly_score).any()
    ):
        raise RuntimeError("At least one row is missing an OOF prediction or anomaly score.")

    for variant, predictions in (
        ("baseline", oof_baseline),
        ("baseline_plus_isolation_score", oof_isolation),
    ):
        metric_rows.append(
            {
                "variant": variant,
                "fold": "OOF",
                "train_rows": len(train),
                "valid_rows": len(train),
                "roc_auc": roc_auc_score(labels, predictions),
                "average_precision": average_precision_score(labels, predictions),
                "best_iteration": np.nan,
            }
        )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / "lightgbm_isolation_forest_metrics.csv", index=False)
    np.save(OUTPUT_DIR / "oof_lightgbm_baseline.npy", oof_baseline)
    np.save(OUTPUT_DIR / "oof_lightgbm_isolation_forest.npy", oof_isolation)
    np.save(OUTPUT_DIR / "oof_isolation_forest_score.npy", oof_anomaly_score)
    np.save(OUTPUT_DIR / "test_lightgbm_baseline.npy", test_baseline)
    np.save(OUTPUT_DIR / "test_lightgbm_isolation_forest.npy", test_isolation)
    np.save(OUTPUT_DIR / "test_isolation_forest_score.npy", test_anomaly_score)
    pd.DataFrame({ID_COLUMN: test[ID_COLUMN], TARGET: test_baseline}).to_csv(
        OUTPUT_DIR / "submission_lightgbm_baseline.csv", index=False
    )
    pd.DataFrame({ID_COLUMN: test[ID_COLUMN], TARGET: test_isolation}).to_csv(
        OUTPUT_DIR / "submission_lightgbm_isolation_forest.csv", index=False
    )
    print("\nFold and overall OOF metrics:")
    print(metrics.to_string(index=False))
    print(f"\nSaved metrics, predictions, models and submissions under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
