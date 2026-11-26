"""LightGBM cho 2 hướng của Đức Anh (Deadline 2), cùng cấu trúc với catboost_experiments.py.

Biến thể:
  baseline : 24 cột gốc (5 cột phân loại dùng kiểu category của LightGBM)
  freq     : baseline + frequency của 5 cột phân loại + cột ghép channel x auth_method
  cat      : baseline + bản categorical của 5 cột số ít giá trị + 2 cột ghép (channel x auth_method, card_type x auth_method)

Chạy đủ (OOF + AUC từng fold + thời gian + dự đoán test):
    python lightgbm_experiments.py --train train.csv --test test.csv
Thử nhanh để kiểm tra code:
    python lightgbm_experiments.py --train train.csv --smoke

Kết quả lưu dần vào cache_lgb_full/, bị dừng giữa chừng thì chạy lại sẽ bỏ qua phần đã xong.
Mọi thống kê (tần suất, danh sách giá trị) chỉ học trên train của từng fold.
Mặc định --threads 1 để tái lập số của các lần chạy trước (300 cây, lr 0.08, 31 lá, seed 0).
"""
import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
LOWCARD = ["cvv_retry_count", "prior_disputes", "day_of_week",
           "txn_count_last_24h", "time_of_day_hour"]
COMBOS_CAT = [("channel", "auth_method"), ("card_type", "auth_method")]
DROP = ["id", "is_fraud", "fold"]


class FreqEncoder:
    def __init__(self, cols, combos=()):
        self.cols, self.combos, self.maps = list(cols), list(combos), {}

    @staticmethod
    def _key(df, spec):
        if isinstance(spec, str):
            return df[spec].astype(str)
        return df[list(spec)].astype(str).agg("|".join, axis=1)

    def fit(self, tr):
        for s in self.cols + self.combos:
            self.maps[s] = self._key(tr, s).value_counts(normalize=True)
        return self

    def transform(self, df):
        out = df.copy()
        for s in self.cols + self.combos:
            name = "freq_" + (s if isinstance(s, str) else "_".join(s))
            out[name] = self._key(df, s).map(self.maps[s]).fillna(0.0)
        return out


def add_cats(df):
    out = df.copy()
    for c in LOWCARD:
        out["cat_" + c] = out[c].astype(str)
    for a, b in COMBOS_CAT:
        out["cat_" + a + "_x_" + b] = out[a].astype(str) + "|" + out[b].astype(str)
    return out


def build(variant, tr, others):
    """Trả về (X_tr, [X_other...]). Chỉ fit trên tr."""
    frames = [tr] + list(others)
    if variant == "freq":
        enc = FreqEncoder(CAT, combos=[("channel", "auth_method")]).fit(tr)
        frames = [enc.transform(f) for f in frames]
    elif variant == "cat":
        frames = [add_cats(f) for f in frames]
    elif variant != "baseline":
        raise ValueError(variant)
    Xs = [f.drop(columns=DROP, errors="ignore").copy() for f in frames]
    cat_cols = CAT + [c for c in Xs[0].columns if c.startswith("cat_")]
    for c in cat_cols:
        cats = sorted(Xs[0][c].astype(str).unique())  # danh sách giá trị học từ train fold
        for X in Xs:
            X[c] = X[c].astype(str).astype(pd.CategoricalDtype(categories=cats))
    return Xs[0], Xs[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default=None, help="nếu có: lưu dự đoán test (trung bình 5 fold)")
    ap.add_argument("--variants", default="baseline,freq,cat")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    train = pd.read_csv(a.train)
    test = pd.read_csv(a.test) if a.test else None
    n_est, folds, tag = 300, list(range(5)), "full"
    if a.smoke:
        train = train.sample(30_000, random_state=0)
        n_est, folds, tag = 20, [0, 1], "smoke"
    cache = f"cache_lgb_{tag}"
    os.makedirs(cache, exist_ok=True)

    rows = []
    for v in a.variants.split(","):
        oof = np.full(len(train), np.nan)
        test_preds = []
        for k in folds:
            f = f"{cache}/{v}_fold{k}.json"
            tr, va = train[train.fold != k], train[train.fold == k]
            d = json.load(open(f)) if os.path.exists(f) else None
            if d is None or (a.test and d.get("pt") is None):
                X_tr, Xo = build(v, tr, [va] + ([test] if a.test else []))
                m = lgb.LGBMClassifier(n_estimators=n_est, learning_rate=0.08, num_leaves=31,
                                       random_state=0, n_jobs=a.threads, verbose=-1)
                t0 = time.time()
                m.fit(X_tr, tr.is_fraud)
                secs = time.time() - t0
                p = m.predict_proba(Xo[0])[:, 1]
                pt = m.predict_proba(Xo[1])[:, 1].tolist() if a.test else None
                d = {"p": p.tolist(), "secs": secs, "pt": pt}
                json.dump(d, open(f, "w"))
            p, secs, pt = np.array(d["p"]), d["secs"], d.get("pt")
            oof[(train.fold == k).values] = p
            if pt is not None:
                test_preds.append(np.array(pt))
            auc = roc_auc_score(va.is_fraud, p)
            rows.append({"variant": v, "fold": k, "roc_auc": round(auc, 6), "seconds": round(secs, 1)})
            print(f"{v:9s} | fold {k} | AUC={auc:.5f} | {secs:.0f}s", flush=True)

        mask = ~np.isnan(oof)
        print(f"{v:9s} | OOF ROC-AUC = {roc_auc_score(train.is_fraud[mask], oof[mask]):.5f}", flush=True)
        pd.DataFrame({"id": train.id, "prediction": oof}).to_csv(f"oof_lgb_{v}_{tag}.csv", index=False)
        if a.test and len(test_preds) == len(folds):
            pd.DataFrame({"id": test.id, "prediction": np.mean(test_preds, axis=0)}) \
                .to_csv(f"test_lgb_{v}_{tag}.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(f"results_lgb_{tag}.csv", index=False)
    piv = res.pivot(index="fold", columns="variant", values="roc_auc")
    print("\nAUC từng fold:\n", piv.to_string())
    if "baseline" in piv:
        for v in piv.columns:
            if v != "baseline":
                d = piv[v] - piv["baseline"]
                print(f"{v} - baseline: " + ", ".join(f"{x:+.5f}" for x in d)
                      + f" | trung bình {d.mean():+.5f}")


if __name__ == "__main__":
    main()
