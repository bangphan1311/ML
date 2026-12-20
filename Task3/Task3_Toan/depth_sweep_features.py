import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


CONTINUOUS_COLUMNS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
INNER_SPLITS = 5
SMOOTH = 20.0
SEED = 42
MISSING_KEY = object()


def build_gpt2_token_features(train_path, test_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained("gpt2")
    train_token_data = pd.read_csv(
        train_path, usecols=CONTINUOUS_COLUMNS, dtype=str
    )
    test_token_data = pd.read_csv(test_path, usecols=CONTINUOUS_COLUMNS, dtype=str)
    token_data = pd.concat([train_token_data, test_token_data], ignore_index=True)
    token_features = {}

    for column in CONTINUOUS_COLUMNS:
        values = token_data[column].astype("string").fillna("__MISSING__").astype(str)
        token_map = {
            value: tokenizer.encode(" " + value).tokens for value in values.unique()
        }
        token_lists = values.map(token_map).tolist()
        components = {
            f"t1_{column}": [tokens[0] if tokens else "" for tokens in token_lists],
            f"t2_{column}": [
                tokens[1] if len(tokens) > 1 else "" for tokens in token_lists
            ],
            f"tl_{column}": [tokens[-1] if tokens else "" for tokens in token_lists],
            f"tn_{column}": [len(tokens) for tokens in token_lists],
        }
        for name, component_values in components.items():
            if name.startswith("tn_"):
                token_features[name] = np.asarray(component_values, dtype=np.int32)
            else:
                codes, _ = pd.factorize(
                    pd.Series(component_values, dtype=object), sort=False
                )
                token_features[name] = codes.astype(np.int32, copy=False)

    return token_features, len(train_token_data)


def build_global_frequency_features(train, test, feature_columns):
    frequency_features = {}
    test_offset = len(train)

    for column in feature_columns:
        values = pd.concat([train[column], test[column]], ignore_index=True)
        values = values.astype(object)
        values.loc[pd.isna(values)] = MISSING_KEY
        codes, _ = pd.factorize(values, sort=False)
        if (codes < 0).any():
            raise RuntimeError(f"Could not encode values for frequency feature {column!r}.")
        counts = np.bincount(codes)
        frequency_features[column] = counts[codes].astype(np.float32, copy=False)

    return frequency_features, test_offset


def _factorize_key(values, name):
    series = pd.Series(values, copy=False).astype(object)
    series.loc[pd.isna(series)] = MISSING_KEY
    codes, uniques = pd.factorize(series, sort=False)
    if (codes < 0).any():
        raise RuntimeError(f"Could not encode values for representation {name!r}.")
    return codes.astype(np.int32, copy=False), len(uniques)


def _target_rates(key_codes, labels, cardinality, prior):
    sums = np.bincount(key_codes, weights=labels, minlength=cardinality)
    counts = np.bincount(key_codes, minlength=cardinality)
    return (sums + prior * SMOOTH) / (counts + SMOOTH)


def _group_aggregation_features(frames, continuous_frames, categorical_columns):
    train_base = continuous_frames[0]
    group_features_by_frame = [{} for _ in frames]

    for group_column in categorical_columns:
        training_keys = frames[0][group_column].astype(object).where(
            frames[0][group_column].notna(), MISSING_KEY
        )
        stats_input = train_base.copy()
        stats_input["_group_key"] = training_keys.to_numpy()
        statistics = stats_input.groupby("_group_key", dropna=False, sort=False)[
            CONTINUOUS_COLUMNS
        ].agg(["mean", "std"])
        global_means = train_base[CONTINUOUS_COLUMNS].mean()
        global_stds = train_base[CONTINUOUS_COLUMNS].std(ddof=1).fillna(0.0)

        for frame_features, frame, continuous_frame in zip(
            group_features_by_frame, frames, continuous_frames
        ):
            keys = frame[group_column].astype(object).where(
                frame[group_column].notna(), MISSING_KEY
            )
            for value_column in CONTINUOUS_COLUMNS:
                means = statistics[(value_column, "mean")]
                stds = statistics[(value_column, "std")].fillna(0.0)
                mapped_mean = keys.map(means).fillna(global_means[value_column])
                mapped_std = keys.map(stds).fillna(global_stds[value_column])
                mean_feature = f"{value_column}_grp_{group_column}_mean"
                std_feature = f"{value_column}_grp_{group_column}_std"
                diff_feature = f"{value_column}_grp_{group_column}_diff"
                frame_features[mean_feature] = mapped_mean.to_numpy(dtype=np.float32)
                frame_features[std_feature] = mapped_std.to_numpy(dtype=np.float32)
                frame_features[diff_feature] = (
                    continuous_frame[value_column].to_numpy(dtype=np.float32)
                    - frame_features[mean_feature]
                )
    return group_features_by_frame


def build_fold_features(
    train,
    test,
    labels,
    train_indices,
    valid_indices,
    feature_columns,
    categorical_columns,
    token_features,
    frequency_features,
    test_offset,
):
    test_indices = np.arange(len(test), dtype=np.int64) + test_offset
    frames = [
        train.iloc[train_indices][feature_columns].copy(),
        train.iloc[valid_indices][feature_columns].copy(),
        test[feature_columns].copy(),
    ]
    engineered_features = [{} for _ in frames]
    continuous_frames = [pd.DataFrame(index=frame.index) for frame in frames]
    for column in CONTINUOUS_COLUMNS:
        train_values = pd.to_numeric(frames[0][column], errors="coerce")
        train_values = train_values.replace([np.inf, -np.inf], np.nan)
        median = train_values.median()
        if pd.isna(median):
            median = 0.0
        for frame_index, (frame, continuous_frame) in enumerate(
            zip(frames, continuous_frames)
        ):
            values = pd.to_numeric(frame[column], errors="coerce")
            continuous_frame[column] = (
                values.replace([np.inf, -np.inf], np.nan)
                .fillna(median)
                .astype(np.float64)
            )
            cents = (np.round(continuous_frame[column].to_numpy() * 100) % 100)
            engineered_features[frame_index][f"cents_{column}"] = cents.astype(
                np.int32
            )

    positions = [train_indices, valid_indices, test_indices]
    for frame_features, row_positions in zip(engineered_features, positions):
        for column in feature_columns:
            frame_features[f"freq_{column}"] = frequency_features[column][row_positions]

    for frame_features, group_features in zip(
        engineered_features,
        _group_aggregation_features(frames, continuous_frames, categorical_columns),
    ):
        frame_features.update(group_features)

    train_labels = np.asarray(labels[train_indices], dtype=np.float64)
    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS, shuffle=True, random_state=SEED
    )
    inner_folds = list(inner_cv.split(np.zeros(len(train_indices)), train_labels))
    train_size = len(train_indices)
    valid_size = len(valid_indices)
    full_positions = np.concatenate(positions)

    def iter_key_arrays():
        for column in feature_columns:
            exact_values = pd.concat(
                [frame[column] for frame in frames], ignore_index=True
            ).to_numpy()
            yield f"exact_{column}", exact_values

        for column in CONTINUOUS_COLUMNS:
            values = np.concatenate(
                [
                    frame[column].to_numpy(dtype=np.float64)
                    for frame in continuous_frames
                ]
            )
            int_part = np.floor(values).astype(np.int64)
            int_str = pd.Series(np.abs(int_part)).astype(str)
            yield f"cents_{column}", (np.round(values * 100) % 100).astype(np.int64)
            yield f"int_{column}", int_part
            yield f"ten_{column}", np.floor(values / 10).astype(np.int64)
            yield f"dec_{column}", np.floor(values * 10 + 1e-6).astype(np.int64)
            yield (
                f"l1_{column}",
                (int_str.str.len() * 10 + int_str.str[0].astype(int)).to_numpy(),
            )
            yield (
                f"l2_{column}",
                (int_str.str.len() * 100 + int_str.str[:2].astype(int)).to_numpy(),
            )

        for name, values in token_features.items():
            yield name, values[full_positions]

    for name, values in iter_key_arrays():
        codes, cardinality = _factorize_key(values, name)
        all_counts = np.bincount(codes)
        for frame_features, row_positions in zip(
            engineered_features,
            [
                np.arange(train_size),
                np.arange(train_size, train_size + valid_size),
                np.arange(train_size + valid_size, len(codes)),
            ],
        ):
            frame_features[f"cnt_{name}"] = all_counts[codes[row_positions]].astype(
                np.float32
            )

        train_codes = codes[:train_size]
        valid_codes = codes[train_size : train_size + valid_size]
        test_codes = codes[train_size + valid_size :]
        train_te = np.zeros(train_size, dtype=np.float32)
        for inner_train, inner_valid in inner_folds:
            inner_labels = train_labels[inner_train]
            rates = _target_rates(
                train_codes[inner_train],
                inner_labels,
                cardinality,
                inner_labels.mean(),
            )
            train_te[inner_valid] = rates[train_codes[inner_valid]]

        full_rates = _target_rates(
            train_codes, train_labels, cardinality, train_labels.mean()
        )
        valid_te = full_rates[valid_codes].astype(np.float32)
        test_te = full_rates[test_codes].astype(np.float32)
        engineered_features[0][f"te_{name}"] = train_te
        engineered_features[1][f"te_{name}"] = valid_te
        engineered_features[2][f"te_{name}"] = test_te

    frames = [
        pd.concat(
            [frame, pd.DataFrame(features, index=frame.index)],
            axis=1,
        )
        for frame, features in zip(frames, engineered_features)
    ]

    numeric_features = [
        column
        for column in frames[0].columns
        if column not in categorical_columns and column not in feature_columns
    ]
    for frame in frames:
        for column in numeric_features:
            if not np.isfinite(frame[column].to_numpy(dtype=np.float64)).all():
                raise ValueError(
                    f"Non-finite engineered numeric feature remains: {column!r}."
                )
    if not (
        list(frames[0].columns)
        == list(frames[1].columns)
        == list(frames[2].columns)
    ):
        raise RuntimeError("Feature columns differ between fold datasets.")

    return frames
