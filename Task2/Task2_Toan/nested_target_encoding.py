from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

EncodingStrategy = Literal["exact", "bin", "quantile"]


def encode_target_features(
    reference: pd.DataFrame,
    apply_to: pd.DataFrame,
    target_col: str,
    columns: list[str],
    strategy: EncodingStrategy,
    smoothing: float = 10,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Fit smoothed target encodings on reference rows and apply them to query rows."""
    if strategy not in {"exact", "bin", "quantile"}:
        raise ValueError(f"Unknown target-encoding strategy: {strategy}")
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative.")
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")

    required = {target_col, *columns}
    missing = required.difference(reference.columns) | set(columns).difference(apply_to.columns)
    if missing:
        raise ValueError(f"Missing columns for target encoding: {sorted(missing)}")
    if reference.empty:
        raise ValueError("Cannot fit target encoding on an empty reference dataset.")

    suffix = {"exact": "_te", "bin": "_bin_te", "quantile": "_qbin_te"}[strategy]
    global_mean = reference[target_col].mean()
    encoded = pd.DataFrame(index=apply_to.index)

    for column in columns:
        if strategy == "exact":
            reference_groups = reference.groupby(column)[target_col].agg(["count", "mean"])
            smoothed = (
                reference_groups["count"] * reference_groups["mean"]
                + smoothing * global_mean
            ) / (reference_groups["count"] + smoothing)
            values = apply_to[column].map(smoothed)
        else:
            if strategy == "bin":
                reference_bins, edges = pd.cut(
                    reference[column],
                    bins=n_bins,
                    labels=False,
                    retbins=True,
                    include_lowest=True,
                )
            else:
                reference_bins, edges = pd.qcut(
                    reference[column],
                    q=n_bins,
                    labels=False,
                    retbins=True,
                    duplicates="drop",
                )
                if len(edges) < 2:
                    encoded[f"{column}{suffix}"] = global_mean
                    continue
                edges = edges.copy()
                edges[0] = -np.inf
                edges[-1] = np.inf

            apply_bins = pd.cut(
                apply_to[column],
                bins=edges,
                labels=False,
                include_lowest=True,
            ).fillna(-1)
            reference_groups = reference.groupby(reference_bins)[target_col].agg(
                ["count", "mean"]
            )
            smoothed = (
                reference_groups["count"] * reference_groups["mean"]
                + smoothing * global_mean
            ) / (reference_groups["count"] + smoothing)
            values = apply_bins.map(smoothed)

        encoded[f"{column}{suffix}"] = values.fillna(global_mean)

    return encoded


def make_nested_target_encoding(
    outer_train: pd.DataFrame,
    outer_valid: pd.DataFrame,
    target_col: str,
    columns: list[str],
    strategy: EncodingStrategy,
    inner_splits: int = 5,
    random_state: int = 42,
    smoothing: float = 10,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create inner-OOF features for outer-train and train-only encodings for outer-valid."""
    inner_cv = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=random_state,
    )
    suffix = {"exact": "_te", "bin": "_bin_te", "quantile": "_qbin_te"}.get(
        strategy
    )
    if suffix is None:
        raise ValueError(f"Unknown target-encoding strategy: {strategy}")
    encoded_columns = [f"{column}{suffix}" for column in columns]
    train_encoded = pd.DataFrame(
        index=outer_train.index,
        columns=encoded_columns,
        dtype="float64",
    )

    for inner_train_positions, inner_valid_positions in inner_cv.split(
        outer_train,
        outer_train[target_col],
    ):
        inner_train = outer_train.iloc[inner_train_positions]
        inner_valid = outer_train.iloc[inner_valid_positions]
        inner_encoded = encode_target_features(
            reference=inner_train,
            apply_to=inner_valid,
            target_col=target_col,
            columns=columns,
            strategy=strategy,
            smoothing=smoothing,
            n_bins=n_bins,
        )
        train_encoded.loc[inner_valid.index, encoded_columns] = inner_encoded

    if train_encoded.isna().any().any():
        raise RuntimeError("Nested target encoding left missing training values.")

    valid_encoded = encode_target_features(
        reference=outer_train,
        apply_to=outer_valid,
        target_col=target_col,
        columns=columns,
        strategy=strategy,
        smoothing=smoothing,
        n_bins=n_bins,
    )
    return train_encoded, valid_encoded
