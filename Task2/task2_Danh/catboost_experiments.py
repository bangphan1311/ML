"""CatBoost cho 2 hướng của Đức Anh (Deadline 2), chạy trên cột `fold` có sẵn trong train.csv.

Biến thể:
  baseline : 24 cột gốc (5 cột phân loại đưa vào cat_features)
  freq     : baseline + frequency của 5 cột phân loại + cột ghép channel x auth_method
  cat      : baseline + bản categorical của 5 cột số ít giá trị + 2 cột ghép (channel x auth_method, card_type x auth_method)

Chạy đủ (OOF + AUC từng fold + thời gian):
    python catboost_experiments.py --train train.csv --threads -1
Thêm dự đoán test (trung bình 5 fold) cho ứng viên tốt:
    python catboost_experiments.py --train train.csv --test test.csv --variants freq --threads -1
Thử nhanh để kiểm tra code (khoảng 1 phút):
    python catboost_experiments.py --train train.csv --smoke

Kết quả được lưu dần vào thư mục cache/, nên nếu bị dừng giữa chừng chạy lại sẽ bỏ qua phần đã xong.
Mọi thống kê (tần suất, danh sách giá trị) chỉ học trên train của từng fold.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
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
    """Trả về (X_tr, [X_other...], danh sách cat_features). Chỉ fit trên tr."""
    frames = [tr] + list(others)
    if variant == "freq":
        enc = FreqEncoder(CAT, combos=[("channel", "auth_method")]).fit(tr)
        frames = [enc.transform(f) for f in frames]
    elif variant == "cat":
        frames = [add_cats(f) for f in frames]
    elif variant != "baseline":
        raise ValueError(variant)
    Xs = [f.drop(columns=DROP, errors="ignore").copy() for f in frames]
    cat_features = CAT + [c for c in Xs[0].columns if c.startswith("cat_")]
    for X in Xs:
        for c in cat_features:
            X[c] = X[c].astype(str)
    return Xs[0], Xs[1:], cat_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default=None, help="nếu có: lưu dự đoán test (trung bình 5 fold)")
    ap.add_argument("--variants", default="baseline,freq,cat")
    ap.add_argument("--threads", type=int, default=-1)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    train = pd.read_csv(a.train)
    test = pd.read_csv(a.test) if a.test else None
    iters, folds, tag = a.iterations, list(range(5)), "full"
    if a.smoke:
        train = train.sample(30_000, random_state=0)
        iters, folds, tag = 20, [0, 1], "smoke"
    os.makedirs(f"cache_{tag}", exist_ok=True)
    variants = a.variants.split(",")

    rows = []
    for v in variants:
        oof = np.full(len(train), np.nan)
        test_preds = []
        for k in folds:
            f = f"cache_{tag}/{v}_fold{k}.json"
            tr, va = train[train.fold != k], train[train.fold == k]
            if os.path.exists(f):
                d = json.load(open(f))
                p = np.array(d["p"]); secs = d["secs"]; pt = d.get("pt")
                if a.test and pt is None:
                    pt = None
            else:
                pt = None
            need = (not os.path.exists(f)) or (a.test and pt is None)
            if need:
                others = [va] + ([test] if a.test else [])
                X_tr, Xo, cats = build(v, tr, others)
                m = CatBoostClassifier(iterations=iters, learning_rate=0.08, depth=6,
                                       random_seed=0, thread_count=a.threads,
                                       verbose=0, cat_features=cats)
                t0 = time.time()
                m.fit(X_tr, tr.is_fraud)
                secs = time.time() - t0
                p = m.predict_proba(Xo[0])[:, 1]
                pt = m.predict_proba(Xo[1])[:, 1].tolist() if a.test else None
                json.dump({"p": p.tolist(), "secs": secs, "pt": pt}, open(f, "w"))
            oof[(train.fold == k).values] = p
            if pt is not None:
                test_preds.append(np.array(pt))
            auc = roc_auc_score(va.is_fraud, p)
            rows.append({"variant": v, "fold": k, "roc_auc": round(auc, 6), "seconds": round(secs, 1)})
            print(f"{v:9s} | fold {k} | AUC={auc:.5f} | {secs:.0f}s", flush=True)

        mask = ~np.isnan(oof)
        print(f"{v:9s} | OOF ROC-AUC = {roc_auc_score(train.is_fraud[mask], oof[mask]):.5f}", flush=True)
        pd.DataFrame({"id": train.id, "prediction": oof}).to_csv(f"oof_cat_{v}_{tag}.csv", index=False)
        if a.test and len(test_preds) == len(folds):
            pd.DataFrame({"id": test.id, "prediction": np.mean(test_preds, axis=0)}) \
                .to_csv(f"test_cat_{v}_{tag}.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(f"results_cat_{tag}.csv", index=False)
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
