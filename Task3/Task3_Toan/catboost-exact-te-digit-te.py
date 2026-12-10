import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
TARGET = "is_fraud"
SMOOTH = 20.0
N_SPLITS = 5
INNER_SPLITS = 5

CATS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
DISCRETE_NUMS = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]
CONTINUOUS_NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
ALL_NUMS = DISCRETE_NUMS + CONTINUOUS_NUMS
ALL_FEATS = ALL_NUMS + FLAGS + CATS


def find_csv(name):
    candidates = [
        Path.cwd() / name,
        PROJECT_ROOT / name,
        PROJECT_ROOT / "Task1" / "task1_Toan" / name,
        BASE_DIR / name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find {name}. Checked: {', '.join(str(p) for p in candidates)}"
    )


def build_feature_keys(full, include_gpt2=True, train_path=None, test_path=None):
    keys = {}
    for column in ALL_FEATS:
        keys[f"exact_{column}"] = (
            full[column].astype(str).values
            if column in CATS
            else full[column].values
        )

    for column in CONTINUOUS_NUMS:
        values = full[column].values
        int_part = np.floor(values).astype(np.int64)
        int_str = pd.Series(int_part).astype(str)
        keys[f"cents_{column}"] = (np.round(values * 100) % 100).astype(np.int64)
        keys[f"int_{column}"] = int_part
        keys[f"ten_{column}"] = np.floor(values / 10).astype(np.int64)
        keys[f"dec_{column}"] = np.floor(values * 10 + 1e-6).astype(np.int64)
        keys[f"l1_{column}"] = (
            int_str.str.len() * 10 + int_str.str[0].astype(int)
        ).values
        keys[f"l2_{column}"] = (
            int_str.str.len() * 100 + int_str.str[:2].astype(int)
        ).values

    if include_gpt2:
        try:
            from tokenizers import Tokenizer

            if train_path is None or test_path is None:
                raise ValueError("CSV paths are required to build GPT-2 token keys.")
            tokenizer = Tokenizer.from_pretrained("gpt2")
            string_data = pd.concat(
                [
                    pd.read_csv(train_path, usecols=CONTINUOUS_NUMS, dtype=str),
                    pd.read_csv(test_path, usecols=CONTINUOUS_NUMS, dtype=str),
                ],
                ignore_index=True,
            )
            for column in CONTINUOUS_NUMS:
                token_map = {
                    value: tokenizer.encode(" " + value).tokens
                    for value in string_data[column].unique()
                }
                token_lists = string_data[column].map(token_map)
                keys[f"t1_{column}"] = token_lists.str[0].values
                keys[f"t2_{column}"] = token_lists.map(
                    lambda tokens: tokens[1] if len(tokens) > 1 else ""
                ).values
                keys[f"tl_{column}"] = token_lists.str[-1].values
                keys[f"tn_{column}"] = token_lists.str.len().values
        except Exception as exc:
            warnings.warn(
                f"GPT-2 token features were not created ({type(exc).__name__}: {exc}). "
                "The run will continue without those features.",
                RuntimeWarning,
            )

    return keys


def build_model_inputs(full, keys):
    key_names = list(keys)
    codes = [
        pd.factorize(pd.Series(keys[name]))[0].astype(np.int32)
        for name in key_names
    ]
    key_matrix = np.column_stack(codes)
    cardinalities = np.array([code.max() + 1 for code in codes], dtype=np.int64)
    del codes

    key_counts = np.column_stack(
        [
            np.bincount(key_matrix[:, index])[key_matrix[:, index]]
            for index in range(key_matrix.shape[1])
        ]
    ).astype(np.float32)

    raw = full[ALL_NUMS + FLAGS].copy()
    for column in CATS:
        raw[column] = pd.factorize(full[column], sort=True)[0].astype(np.int16)
    for column in CONTINUOUS_NUMS:
        raw[f"cents_{column}"] = (
            np.round(full[column].values * 100) % 100
        ).astype(np.int16)
    for column in ALL_FEATS:
        raw[f"freq_{column}"] = full[column].map(
            full[column].value_counts()
        ).astype(np.float32)

    feature_columns = (
        list(raw.columns)
        + [f"te_{name}" for name in key_names]
        + [f"cnt_{name}" for name in key_names]
    )
    raw_values = raw.values.astype(np.float32)
    del raw, keys
    return key_matrix, cardinalities, key_counts, raw_values, feature_columns, key_names


def te_rate(key_codes, labels, cardinality, prior, smooth):
    sums = np.bincount(key_codes, weights=labels, minlength=cardinality)
    counts = np.bincount(key_codes, minlength=cardinality)
    return (sums + prior * smooth) / (counts + smooth)


def compute_nested_te_for_fold(
    train_idx,
    val_idx,
    labels,
    key_matrix,
    cardinalities,
    n_train,
    smooth=SMOOTH,
    inner_splits=INNER_SPLITS,
    seed=42,
):
    fold_labels = labels[train_idx].astype(np.float64)
    train_keys = key_matrix[train_idx]
    val_keys = key_matrix[val_idx]
    test_keys = key_matrix[n_train:]

    train_te = np.zeros(train_keys.shape, dtype=np.float32)
    val_te = np.zeros(val_keys.shape, dtype=np.float32)
    test_te = np.zeros(test_keys.shape, dtype=np.float32)
    inner_cv = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=seed
    )
    inner_folds = list(inner_cv.split(np.zeros(len(train_idx)), fold_labels))

    for column in range(key_matrix.shape[1]):
        for inner_train, inner_val in inner_folds:
            rates = te_rate(
                train_keys[inner_train, column],
                fold_labels[inner_train],
                cardinalities[column],
                fold_labels[inner_train].mean(),
                smooth,
            )
            train_te[inner_val, column] = rates[
                train_keys[inner_val, column]
            ]

        full_rates = te_rate(
            train_keys[:, column],
            fold_labels,
            cardinalities[column],
            fold_labels.mean(),
            smooth,
        )
        val_te[:, column] = full_rates[val_keys[:, column]]
        test_te[:, column] = full_rates[test_keys[:, column]]

    return train_te, val_te, test_te


def make_model_frame(raw_values, target_te, key_counts, feature_columns):
    frame = pd.DataFrame(
        np.hstack([raw_values, target_te, key_counts]),
        columns=feature_columns,
    )
    for column in CATS:
        frame[column] = frame[column].astype(np.int32)
    return frame


def main():
    started = time.time()
    train_path = find_csv("train.csv")
    test_path = find_csv("test.csv")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    missing_columns = sorted(set(ALL_FEATS + [TARGET]) - set(train.columns))
    missing_test_columns = sorted(set(ALL_FEATS) - set(test.columns))
    if missing_columns or missing_test_columns:
        raise ValueError(
            f"Missing train columns: {missing_columns}; "
            f"missing test columns: {missing_test_columns}"
        )

    labels = train[TARGET].astype(int).to_numpy()
    n_train = len(train)
    n_test = len(test)
    full = pd.concat([train[ALL_FEATS], test[ALL_FEATS]], ignore_index=True)

    print(f"Reading train={train_path}, test={test_path}")
    print("Building the same Exact + Digit + optional GPT-2 keys as the LightGBM pipeline.")
    keys = build_feature_keys(
        full,
        include_gpt2=True,
        train_path=train_path,
        test_path=test_path,
    )
    (
        key_matrix,
        cardinalities,
        key_counts,
        raw_values,
        feature_columns,
        key_names,
    ) = build_model_inputs(full, keys)
    print(
        f"Built {len(key_names)} keys and {len(feature_columns)} model features "
        f"in {time.time() - started:.1f}s."
    )

    model_dir = BASE_DIR / "catboost_nested_digit_te_exact_te_models"
    output_dir = BASE_DIR / "catboost_nested_digit_te_exact_te"
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "feature_columns.json").open("w", encoding="utf-8") as file:
        json.dump(feature_columns, file, ensure_ascii=False, indent=2)
    with (output_dir / "categorical_features.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(CATS, file, ensure_ascii=False, indent=2)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof_predictions = np.zeros(n_train, dtype=np.float64)
    test_predictions = np.zeros(n_test, dtype=np.float64)

    catboost_params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 3000,
        "learning_rate": 0.03,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "thread_count": -1,
        "allow_writing_files": False,
        "verbose": False,
    }

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(np.zeros(n_train), labels)
    ):
        fold_started = time.time()
        train_te, val_te, test_te = compute_nested_te_for_fold(
            train_idx,
            val_idx,
            labels,
            key_matrix,
            cardinalities,
            n_train,
            smooth=SMOOTH,
            inner_splits=INNER_SPLITS,
            seed=42 + fold,
        )

        X_train = make_model_frame(
            raw_values[train_idx],
            train_te,
            key_counts[train_idx],
            feature_columns,
        )
        X_val = make_model_frame(
            raw_values[val_idx],
            val_te,
            key_counts[val_idx],
            feature_columns,
        )
        X_test = make_model_frame(
            raw_values[n_train:],
            test_te,
            key_counts[n_train:],
            feature_columns,
        )

        feature_order_ok = list(X_val.columns) == feature_columns
        print(f"Fold {fold} | Feature order matches: {feature_order_ok}")
        if not feature_order_ok:
            raise AssertionError("Validation feature order differs from training.")
        if list(X_test.columns) != feature_columns:
            raise AssertionError("Test feature order differs from training.")

        val_nan_count = int(np.isnan(X_val.to_numpy(dtype=np.float64)).sum())
        train_pool = Pool(
            X_train,
            label=labels[train_idx],
            cat_features=CATS,
        )
        val_pool = Pool(
            X_val,
            label=labels[val_idx],
            cat_features=CATS,
        )
        test_pool = Pool(X_test, cat_features=CATS)

        model = CatBoostClassifier(
            **catboost_params,
            random_seed=42 + fold,
            early_stopping_rounds=300,
        )
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

        model_path = model_dir / f"catboost_fold_{fold}.cbm"
        model.save_model(str(model_path))
        np.savez(
            model_dir / f"diagnostics_fold_{fold}.npz",
            feature_cols=np.asarray(feature_columns, dtype=str),
            val_nan_count=np.int64(val_nan_count),
            best_iteration=np.int64(model.get_best_iteration()),
        )

        val_probabilities = model.predict_proba(val_pool)[:, 1]
        test_probabilities = model.predict_proba(test_pool)[:, 1]
        oof_predictions[val_idx] = val_probabilities
        test_predictions += test_probabilities / N_SPLITS

        fold_auc = roc_auc_score(labels[val_idx], val_probabilities)
        fold_ap = average_precision_score(labels[val_idx], val_probabilities)
        print(
            f"Fold {fold} | ROC-AUC: {fold_auc:.5f} | PR-AUC: {fold_ap:.5f} "
            f"| Best iteration: {model.get_best_iteration()} "
            f"| X_val NaNs: {val_nan_count} "
            f"| Time: {time.time() - fold_started:.1f}s"
        )

        del X_train, X_val, X_test, train_pool, val_pool, test_pool

    binary_predictions = (oof_predictions >= 0.5).astype(int)
    print("\n==================================================")
    print(f"OVERALL OOF ROC-AUC   : {roc_auc_score(labels, oof_predictions):.6f}")
    print(
        f"OVERALL OOF PR-AUC    : "
        f"{average_precision_score(labels, oof_predictions):.6f}"
    )
    print(
        f"OVERALL OOF PRECISION : "
        f"{precision_score(labels, binary_predictions, zero_division=0):.5f}"
    )
    print(
        f"OVERALL OOF RECALL    : "
        f"{recall_score(labels, binary_predictions, zero_division=0):.5f}"
    )

    submission = pd.DataFrame(
        {"id": test["id"].values, TARGET: test_predictions}
    )
    submission.to_csv(
        output_dir / "submission_catboost_nested_digit_te.csv",
        index=False,
    )
    np.save(output_dir / "oof_catboost_nested_digit_te.npy", oof_predictions)
    np.save(output_dir / "test_catboost_nested_digit_te.npy", test_predictions)
    print(f"Saved models to {model_dir}")
    print(f"Saved predictions to {output_dir}")


if __name__ == "__main__":
    main()
