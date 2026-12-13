"""Leakage-aware, same-fold feature ablation for LightGBM and CatBoost.

Run from the repository root:
  .venv/Scripts/python.exe Task3/Task3_Toan/run_feature_ablation.py

Outputs (fold metrics, pooled OOF metrics, and OOF scores) go under
Task3/Task3_Toan/ablation_results/. Target encodings are nested within each
predefined outer fold. Feature extractors are fit using that outer fold's
training partition only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = ROOT / "Task1" / "task1_Toan" / "train.csv"
OUT = Path(__file__).resolve().parent / "ablation_results"
TARGET, FOLD, ID = "is_fraud", "fold", "id"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
LOWCARD = ["cvv_retry_count", "prior_disputes", "day_of_week",
           "txn_count_last_24h", "time_of_day_hour"]
DISCRETE_NUMS = ["txn_count_last_24h", "card_age_months", "customer_age",
                 "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes"]
CONTINUOUS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
              "account_balance_usd", "velocity_score", "merchant_risk_score"]
RAW_DROP = [ID, TARGET, FOLD]
METHODS = ["baseline", "frequency", "lowcard_combo", "exact_te", "equal_width_te",
           "quantile_te", "gpt2_tokens", "group_aggregation", "extended_iforest", "dae_loss"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def raw_frames(tr: pd.DataFrame, va: pd.DataFrame, backend: str):
    a, b = tr.drop(columns=RAW_DROP, errors="ignore").copy(), va.drop(columns=RAW_DROP, errors="ignore").copy()
    cat_cols = list(CATS)
    for c in CATS:
        a[c] = a[c].fillna("__MISSING__").astype(str)
        b[c] = b[c].fillna("__MISSING__").astype(str)
    for c in BOOLS:
        a[c] = a[c].astype("int8")
        b[c] = b[c].astype("int8")
    if backend == "lightgbm":
        # Align category levels across the outer train/validation pair; unseen values become NaN.
        for c in CATS:
            levels = pd.Index(a[c].unique())
            a[c] = pd.Categorical(a[c], categories=levels)
            b[c] = pd.Categorical(b[c], categories=levels)
    return a, b, cat_cols


def add_categories(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], backend: str):
    if backend == "lightgbm":
        for c in cols:
            levels = pd.Index(a[c].astype(str).fillna("__MISSING__").unique())
            a[c] = pd.Categorical(a[c].astype(str).fillna("__MISSING__"), categories=levels)
            b[c] = pd.Categorical(b[c].astype(str).fillna("__MISSING__"), categories=levels)
    return a, b


def composite_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = df[cols[0]].astype("string").fillna("__MISSING__")
    for c in cols[1:]:
        out = out.str.cat(df[c].astype("string").fillna("__MISSING__"), sep="|")
    return out


def smoothed_map(keys: pd.Series, y: np.ndarray, prior: float, smooth: float) -> dict:
    tmp = pd.DataFrame({"k": keys.astype(str).to_numpy(), "y": y})
    g = tmp.groupby("k", sort=False)["y"].agg(["sum", "count"])
    return ((g["sum"] + smooth * prior) / (g["count"] + smooth)).to_dict()


def make_te_keys(df: pd.DataFrame, kind: str, edges: dict | None = None):
    """Create exact-value or binned keys; edges are learned from the fit partition."""
    keys = {}
    cols = DISCRETE_NUMS if kind == "exact" else CONTINUOUS
    for c in cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        if kind == "exact":
            keys[c] = vals.astype("string").fillna("__NA__")
        else:
            if edges is None or c not in edges:
                raise ValueError("Bin edges must be supplied for transform data")
            keys[c] = pd.cut(vals, bins=edges[c], labels=False, include_lowest=True).astype("Int64").astype(str)
    return pd.DataFrame(keys, index=df.index)


def fit_bin_edges(df: pd.DataFrame, kind: str) -> dict:
    out = {}
    for c in CONTINUOUS:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if kind == "equal_width":
            _, e = pd.cut(x, bins=10, labels=False, retbins=True, duplicates="drop")
        else:
            _, e = pd.qcut(x, q=10, labels=False, retbins=True, duplicates="drop")
        e = np.asarray(e, dtype=float)
        e[0], e[-1] = -np.inf, np.inf
        # Protect against degenerate constant columns.
        if len(np.unique(e)) < 2:
            e = np.array([-np.inf, np.inf])
        out[c] = e
    return out


def nested_te(tr: pd.DataFrame, va: pd.DataFrame, y: np.ndarray, mode: str,
              seed: int, smooth: float = 10.0, inner_splits: int = 5):
    """Inner-OOF encodings for outer-train; outer-train statistics for outer-val."""
    kind = "exact" if mode == "exact_te" else ("equal_width" if mode == "equal_width_te" else "quantile")
    train_out = np.zeros((len(tr), len(DISCRETE_NUMS) if kind == "exact" else len(CONTINUOUS)), dtype=np.float32)
    val_out = np.zeros((len(va), train_out.shape[1]), dtype=np.float32)
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    y = np.asarray(y, dtype=np.int8)

    def get_keys(frame, edges=None):
        if kind == "exact":
            return make_te_keys(frame, "exact")
        return make_te_keys(frame, "bin", edges)

    for i_tr, i_hold in skf.split(np.zeros(len(tr)), y):
        fit_df, hold_df = tr.iloc[i_tr], tr.iloc[i_hold]
        fit_y = y[i_tr]
        if kind == "exact":
            k_fit, k_hold = get_keys(fit_df), get_keys(hold_df)
        else:
            e = fit_bin_edges(fit_df, kind)
            k_fit, k_hold = get_keys(fit_df, e), get_keys(hold_df, e)
        prior = float(fit_y.mean())
        for j, c in enumerate(k_fit.columns):
            mp = smoothed_map(k_fit[c], fit_y, prior, smooth)
            train_out[i_hold, j] = k_hold[c].astype(str).map(mp).fillna(prior).to_numpy(np.float32)

    if kind == "exact":
        k_fit, k_val = get_keys(tr), get_keys(va)
    else:
        e = fit_bin_edges(tr, kind)
        k_fit, k_val = get_keys(tr, e), get_keys(va, e)
    prior = float(y.mean())
    for j, c in enumerate(k_fit.columns):
        mp = smoothed_map(k_fit[c], y, prior, smooth)
        val_out[:, j] = k_val[c].astype(str).map(mp).fillna(prior).to_numpy(np.float32)
    names = [f"{mode}_{c}" for c in k_fit.columns]
    return pd.DataFrame(train_out, columns=names, index=tr.index), pd.DataFrame(val_out, columns=names, index=va.index)


def add_frequency(a, b):
    specs = [[c] for c in CATS] + [["channel", "auth_method"]]
    aa, bb = a.copy(), b.copy()
    for cols in specs:
        name = "freq_" + "_x_".join(cols)
        k = composite_key(aa, cols)
        counts = k.value_counts(normalize=True)
        aa[name] = k.map(counts).astype(np.float32)
        bb[name] = composite_key(bb, cols).map(counts).fillna(0).astype(np.float32)
    return aa, bb


def add_lowcard_combo(a, b, backend):
    aa, bb = a.copy(), b.copy()
    names = []
    for c in LOWCARD:
        name = f"cat_{c}"
        aa[name], bb[name] = aa[c].astype(str), bb[c].astype(str)
        names.append(name)
    for cols in [["channel", "auth_method"], ["card_type", "auth_method"]]:
        name = "cat_" + "_x_".join(cols)
        aa[name], bb[name] = composite_key(aa, cols), composite_key(bb, cols)
        names.append(name)
    aa, bb = add_categories(aa, bb, names, backend)
    return aa, bb, names


def add_gpt2(a, b, tokenizer):
    aa, bb = a.copy(), b.copy()
    for c in CONTINUOUS:
        # Match the token-key construction used in the Task3 notebooks.
        vals = pd.concat([aa[c], bb[c]], axis=0).map(lambda x: "" if pd.isna(x) else str(x))
        unique_values = vals.unique().tolist()
        token_map = {x: tokenizer.encode(" " + x).tokens for x in unique_values}
        tok = vals.map(token_map)
        n = len(aa)
        tr_tok, va_tok = tok.iloc[:n], tok.iloc[n:]
        for suffix, fn in [("t1", lambda z: z[0] if z else ""),
                           ("t2", lambda z: z[1] if len(z) > 1 else ""),
                           ("tl", lambda z: z[-1] if z else ""),
                           ("tn", lambda z: str(len(z)))]:
            name = f"gpt_{suffix}_{c}"
            aa[name] = tr_tok.map(fn).to_numpy()
            bb[name] = va_tok.map(fn).to_numpy()
    return aa, bb, [c for c in aa.columns if c.startswith("gpt_")]


def add_group_aggregation(a, b):
    aa, bb = a.copy(), b.copy()
    num_cols = [c for c in CONTINUOUS if c in aa]
    for cat in CATS:
        groups = aa[cat].astype(str).fillna("__MISSING__")
        for num in num_cols:
            stats = aa.assign(_g=groups).groupby("_g", observed=False)[num].agg(["mean", "std"])
            means = groups.map(stats["mean"])
            stds = groups.map(stats["std"])
            vgroups = bb[cat].astype(str).fillna("__MISSING__")
            vmean, vstd = vgroups.map(stats["mean"]), vgroups.map(stats["std"])
            for suffix, xtr, xva in [
                ("mean", means, vmean), ("std", stds, vstd),
                ("diff", aa[num] - means, bb[num] - vmean),
            ]:
                name = f"{num}_by_{cat}_{suffix}"
                aa[name] = xtr.fillna(0).astype(np.float32)
                bb[name] = xva.fillna(0).astype(np.float32)
    return aa, bb


def add_eif(a, b, seed: int):
    try:
        from isotree import IsolationForest
    except ImportError as e:
        raise RuntimeError("Extended Isolation Forest cần package 'isotree'; cài package rồi chạy lại.") from e
    cols = [c for c in a.columns if c not in RAW_DROP]
    xtr, xva = a[cols].copy(), b[cols].copy()
    for c in CATS + [c for c in BOOLS if c in cols]:
        if c in xtr:
            xtr[c] = xtr[c].astype("category")
            xva[c] = pd.Categorical(xva[c].astype(str), categories=xtr[c].cat.categories)
    model = IsolationForest(ndim=3, ntrees=200, sample_size=256, standardize_data=True,
                            coefs="normal", categ_split_type="subset", missing_action="auto",
                            n_jobs=-1, random_seed=seed)
    model.fit(xtr)
    aa, bb = a.copy(), b.copy()
    aa["eif_score"] = model.predict(xtr).astype(np.float32)
    bb["eif_score"] = model.predict(xva).astype(np.float32)
    return aa, bb


class DAE:
    def __init__(self, input_dim: int):
        import torch
        import torch.nn as nn
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(.1),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.SiLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Linear(32, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(.1),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Linear(128, input_dim),
        ).to(self.device)
        self.noise_std, self.mask_prob = .2, .15

    def fit_score(self, xfit: np.ndarray, xtrain_score: np.ndarray, xva: np.ndarray, seed: int):
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        xfit = torch.from_numpy(xfit.astype(np.float32))
        xtr_score = torch.from_numpy(xtrain_score.astype(np.float32))
        xva = torch.from_numpy(xva.astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xfit), batch_size=2048, shuffle=True)
        normals = xfit
        rng = np.random.RandomState(seed)
        idx = rng.permutation(len(normals)); cut = max(1, int(.9 * len(idx)))
        fit_idx, val_idx = idx[:cut], idx[cut:]
        best, best_state, wait = float("inf"), None, 0
        for _ in range(35):
            self.net.train()
            for (batch,) in loader:
                batch = batch.to(self.device)
                noise = batch + self.noise_std * torch.randn_like(batch)
                noise = torch.nn.functional.dropout(noise, p=self.mask_prob, training=True)
                opt.zero_grad(set_to_none=True)
                loss = torch.mean((self.net(noise) - batch) ** 2)
                loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                vv = normals[val_idx].to(self.device)
                score = torch.mean((self.net(vv) - vv) ** 2).item()
            if score < best:
                best, wait = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= 6: break
        if best_state: self.net.load_state_dict(best_state)
        self.net.eval()
        def loss_scores(x):
            out = []
            with torch.no_grad():
                for start in range(0, len(x), 4096):
                    z = x[start:start+4096].to(self.device)
                    out.append(torch.mean((self.net(z)-z)**2, dim=1).cpu().numpy())
            return np.concatenate(out).astype(np.float32)
        return loss_scores(xtr_score), loss_scores(xva)


def add_dae(a, b, ytr, seed):
    num_cols = a.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in a.columns if c not in num_cols]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                           ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ], sparse_threshold=0)
    normal = np.asarray(ytr) == 0
    prep.fit(a.loc[normal])
    xa = prep.transform(a).astype(np.float32)
    xb = prep.transform(b).astype(np.float32)
    model = DAE(xa.shape[1])
    # DAE is fit only on normal examples from the outer training fold.
    sca, scb = model.fit_score(xa[normal], xa, xb, seed)
    aa, bb = a.copy(), b.copy()
    aa["dae_loss"] = sca
    bb["dae_loss"] = scb
    return aa, bb


def prepare_variant(tr, va, ytr, method, backend, seed, tokenizer=None):
    a, b, cat_cols = raw_frames(tr, va, backend)
    if method == "baseline":
        return a, b, cat_cols
    if method == "frequency":
        a, b = add_frequency(a, b)
    elif method == "lowcard_combo":
        a, b, extra = add_lowcard_combo(a, b, backend); cat_cols += extra
    elif method in {"exact_te", "equal_width_te", "quantile_te"}:
        etr, eva = nested_te(tr, va, ytr, method, seed)
        a = pd.concat([a, etr], axis=1); b = pd.concat([b, eva], axis=1)
    elif method == "gpt2_tokens":
        a, b, extra = add_gpt2(a, b, tokenizer); cat_cols += extra
    elif method == "group_aggregation":
        a, b = add_group_aggregation(a, b)
    elif method == "extended_iforest":
        a, b = add_eif(a, b, seed)
    elif method == "dae_loss":
        a, b = add_dae(a, b, ytr, seed)
    return a, b, cat_cols


def fit_predict(xtr, ytr, xva, cat_cols, backend, seed, iterations):
    if backend == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(n_estimators=iterations, learning_rate=.08, num_leaves=31,
                                   random_state=seed, n_jobs=-1, verbosity=-1)
        model.fit(xtr, ytr, categorical_feature=[c for c in cat_cols if c in xtr.columns])
    else:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=iterations, learning_rate=.08, depth=6,
                                   random_seed=seed, thread_count=-1, verbose=False,
                                   allow_writing_files=False)
        model.fit(xtr, ytr, cat_features=[c for c in cat_cols if c in xtr.columns])
    return model.predict_proba(xva)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--iterations", type=int, default=300,
                    help="Fixed number of boosting iterations for a fair, bounded ablation run.")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--backends", default="lightgbm,catboost")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.train)
    if FOLD not in data: raise ValueError("train.csv must contain the preassigned fold column")
    folds = sorted(data[FOLD].unique())
    methods, backends = args.methods.split(","), args.backends.split(",")
    tokenizer = None
    if "gpt2_tokens" in methods:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_pretrained("gpt2")
    fold_rows, oof_rows = [], []
    for backend in backends:
        for method in methods:
            oof = np.full(len(data), np.nan, dtype=np.float32)
            print(f"\n[{backend}] {method}", flush=True)
            for fold in folds:
                tic = time.time()
                mtr, mva = data[FOLD] != fold, data[FOLD] == fold
                tr, va = data.loc[mtr].copy(), data.loc[mva].copy()
                ytr, yva = tr[TARGET].to_numpy(np.int8), va[TARGET].to_numpy(np.int8)
                xtr, xva, cats = prepare_variant(tr, va, ytr, method, backend,
                                                args.seed + int(fold), tokenizer)
                pred = fit_predict(xtr, ytr, xva, cats, backend, args.seed + int(fold), args.iterations)
                oof[mva.to_numpy()] = pred
                auc = roc_auc_score(yva, pred)
                ap_score = average_precision_score(yva, pred)
                fold_rows.append({"backend": backend, "method": method, "fold": int(fold),
                                  "roc_auc": auc, "average_precision": ap_score,
                                  "seconds": time.time() - tic})
                print(f" fold={fold} ROC-AUC={auc:.6f} AP={ap_score:.6f} ({time.time()-tic:.1f}s)", flush=True)
            pooled_auc = roc_auc_score(data[TARGET], oof)
            pooled_ap = average_precision_score(data[TARGET], oof)
            summary = {"backend": backend, "method": method, "roc_auc_oof": pooled_auc,
                       "average_precision_oof": pooled_ap, "iterations": args.iterations,
                       "folds": len(folds)}
            oof_rows.append(summary)
            np.save(OUT / f"oof_{backend}_{method}.npy", oof)
            pd.DataFrame(fold_rows).query("backend == @backend and method == @method").to_csv(
                OUT / f"fold_metrics_{backend}_{method}.csv", index=False)
            pd.DataFrame([summary]).to_csv(OUT / f"summary_{backend}_{method}.csv", index=False)
            print(f" OOF ROC-AUC={pooled_auc:.6f} AP={pooled_ap:.6f}", flush=True)
    pd.DataFrame(fold_rows).to_csv(OUT / "fold_metrics_all.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(OUT / "summary_all.csv", index=False)
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
