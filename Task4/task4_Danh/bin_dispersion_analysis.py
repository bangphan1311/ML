import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

TRAIN_PATH = r"D:\FILE VJPPRO\Machine Learning\ML\Task1\task1_Toan\train.csv"
df = pd.read_csv(TRAIN_PATH)

CONT_COLS = [
    "merchant_risk_score",
    "velocity_score",
    "amount_usd",
    "account_balance_usd",
    "distance_from_home_km",
    "hours_since_last_txn",
]

TARGET = "is_fraud"
FOLD_COL = "fold"
SMOOTH_M = 10.0
N_BINS = 10
FOLDS = sorted(df[FOLD_COL].unique())


def compute_vf(values, bins, y, global_mean, smooth_m=10.0):
    tmp = pd.DataFrame({"v": values, "b": bins, "y": y})
    # Smoothed value-level rate p_v
    v_stats = tmp.groupby(["b", "v"], observed=True)["y"].agg(["count", "sum"]).reset_index()
    v_stats["p_v"] = (v_stats["sum"] + smooth_m * global_mean) / (v_stats["count"] + smooth_m)
    v_stats["p_v_raw"] = v_stats["sum"] / v_stats["count"]

    # Bin-level rate p_b
    b_stats = tmp.groupby("b", observed=True)["y"].agg(["count", "sum"]).reset_index()
    b_stats.rename(columns={"count": "n_b", "sum": "sum_b"}, inplace=True)
    b_stats["p_b"] = (b_stats["sum_b"] + smooth_m * global_mean) / (b_stats["n_b"] + smooth_m)
    b_stats["p_b_raw"] = b_stats["sum_b"] / b_stats["n_b"]

    merged = v_stats.merge(b_stats[["b", "n_b", "p_b", "p_b_raw"]], on="b", how="left")
    merged["w_sq_diff_smooth"] = (merged["count"] / merged["n_b"]) * (merged["p_v"] - merged["p_b"]) ** 2
    merged["w_sq_diff_raw"] = (merged["count"] / merged["n_b"]) * (merged["p_v_raw"] - merged["p_b_raw"]) ** 2

    vb = merged.groupby("b", observed=True)[["n_b", "w_sq_diff_smooth", "w_sq_diff_raw"]].agg(
        {"n_b": "first", "w_sq_diff_smooth": "sum", "w_sq_diff_raw": "sum"}
    )
    n_total = len(tmp)
    vf_smooth = float((vb["n_b"] / n_total * vb["w_sq_diff_smooth"]).sum())
    vf_raw = float((vb["n_b"] / n_total * vb["w_sq_diff_raw"]).sum())
    return vf_smooth, vf_raw, len(b_stats)


def fit_map_bins(train_s, val_s, kind):
    if kind == "Equal-width":
        tr_b, edges = pd.cut(train_s, bins=N_BINS, labels=False, retbins=True, include_lowest=True)
        edges[0] = -np.inf
        edges[-1] = np.inf
        va_b = pd.cut(val_s, bins=edges, labels=False, include_lowest=True)
    else:
        tr_b, edges = pd.qcut(train_s, q=N_BINS, labels=False, retbins=True, duplicates="drop")
        edges[0] = -np.inf
        edges[-1] = np.inf
        va_b = pd.cut(val_s, bins=edges, labels=False, include_lowest=True)
    return tr_b.to_numpy(), va_b.to_numpy()


rows = []
y_all = df[TARGET].to_numpy()

for col in CONT_COLS:
    # Single-feature OOF Exact TE
    oof_exact = np.zeros(len(df), dtype=np.float64)
    for k in FOLDS:
        tr_mask = df[FOLD_COL] != k
        va_mask = df[FOLD_COL] == k
        tr_df = df.loc[tr_mask]
        va_df = df.loc[va_mask]
        gmean = tr_df[TARGET].mean()
        st = tr_df.groupby(col)[TARGET].agg(["count", "mean"])
        sm = (st["count"] * st["mean"] + SMOOTH_M * gmean) / (st["count"] + SMOOTH_M)
        oof_exact[va_mask] = va_df[col].map(sm).fillna(gmean).to_numpy()

    exact_auc = roc_auc_score(y_all, oof_exact)
    exact_ap = average_precision_score(y_all, oof_exact)
    n_unique = df[col].nunique()

    for kind in ["Quantile", "Equal-width"]:
        vf_tr_sm_list, vf_va_sm_list = [], []
        vf_tr_raw_list, vf_va_raw_list = [], []
        nbins_list = []
        oof_bin = np.zeros(len(df), dtype=np.float64)

        for k in FOLDS:
            tr_mask = df[FOLD_COL] != k
            va_mask = df[FOLD_COL] == k
            tr_df = df.loc[tr_mask]
            va_df = df.loc[va_mask]
            gmean_tr = tr_df[TARGET].mean()
            gmean_va = va_df[TARGET].mean()

            tr_b, va_b = fit_map_bins(tr_df[col], va_df[col], kind)

            vf_tr_sm, vf_tr_raw, nb_tr = compute_vf(tr_df[col].to_numpy(), tr_b, tr_df[TARGET].to_numpy(), gmean_tr, SMOOTH_M)
            vf_va_sm, vf_va_raw, _ = compute_vf(va_df[col].to_numpy(), va_b, va_df[TARGET].to_numpy(), gmean_va, SMOOTH_M)

            vf_tr_sm_list.append(vf_tr_sm)
            vf_va_sm_list.append(vf_va_sm)
            vf_tr_raw_list.append(vf_tr_raw)
            vf_va_raw_list.append(vf_va_raw)
            nbins_list.append(nb_tr)

            # Out-of-fold Bin TE prediction
            tmp_tr = pd.DataFrame({"b": tr_b, "y": tr_df[TARGET].to_numpy()})
            st_b = tmp_tr.groupby("b")["y"].agg(["count", "mean"])
            sm_b = (st_b["count"] * st_b["mean"] + SMOOTH_M * gmean_tr) / (st_b["count"] + SMOOTH_M)
            oof_bin[va_mask] = pd.Series(va_b).map(sm_b).fillna(gmean_tr).to_numpy()

        bin_auc = roc_auc_score(y_all, oof_bin)
        bin_ap = average_precision_score(y_all, oof_bin)

        rows.append({
            "feature": col,
            "unique": n_unique,
            "bin_type": kind,
            "n_bins": int(np.mean(nbins_list)),
            "vf_train_mean": np.mean(vf_tr_sm_list),
            "vf_train_std": np.std(vf_tr_sm_list),
            "vf_val_mean": np.mean(vf_va_sm_list),
            "vf_val_std": np.std(vf_va_sm_list),
            "vf_train_raw": np.mean(vf_tr_raw_list),
            "exact_auc": exact_auc,
            "bin_auc": bin_auc,
            "delta_auc": exact_auc - bin_auc,
            "exact_ap": exact_ap,
            "bin_ap": bin_ap,
            "delta_ap": exact_ap - bin_ap,
        })

res = pd.DataFrame(rows)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 180)
print(res.to_string(index=False))
res.to_csv(r"C:\Users\Baken\.gemini\antigravity\brain\0e3b2d8e-be50-4a9d-8fd8-87f3acdaad1d\scratch\bin_dispersion_summary.csv", index=False)
