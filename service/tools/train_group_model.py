"""
Train and benchmark the group-mode echo-chamber model on random synthetic chat groups.

  1. Generate labelled groups as Telegram exports (tools/generate_group_data.py), each
     dataset with its own seed and writing style, for training and a held-out test set.
  2. Read them with the service's own code path (export reader, keyword list, group
     features).
  3. Compare on groups the service judges (100+ messages, 5+ members): "agreement only"
     (share of agreeing answers), the fallback rule, and the trained LightGBM model.
  4. Save the model to models/echo_group_model.txt.

    python3 tools/train_group_model.py
    python3 tools/train_group_model.py --train-messages 60000000 --sets 6
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import polars as pl

sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_group_data import generate  # noqa: E402
from echo_engine.groups import (DECISION_THRESHOLD, G_FEATURES, GROUP_MIN_MEMBERS, GROUP_MIN_MESSAGES,  # noqa: E402
                                GROUP_MODEL_PATH, group_table, verdicts)


def dataset(messages: int, sets: int, seed: int, max_group: int, tmp_root: str | None) -> pl.DataFrame:
    parts = []
    for i in range(sets):
        tmp = tempfile.mkdtemp(dir=tmp_root)
        out = os.path.join(tmp, "g")
        info = generate(out, messages // sets, seed + i, max_group)
        t = group_table(out, tmp_root=tmp)
        lab = pl.read_csv(info["labels"], schema_overrides={"group_id": pl.Utf8})
        parts.append(t.join(lab.drop("messages", "members"), on="group_id").with_columns(pl.lit(seed + i).alias("set")))
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"  set {seed + i}: {info['groups']:,} groups, {info['messages']:,} messages", flush=True)
    d = pl.concat(parts)
    return d.filter((pl.col("messages") >= GROUP_MIN_MESSAGES) & (pl.col("members") >= GROUP_MIN_MEMBERS))


def report(name: str, y: np.ndarray, pred: np.ndarray, d: pl.DataFrame) -> None:
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    tn, fn = int((~pred & ~y).sum()), int((~pred & y).sum())
    print(f"{name:22s} accuracy {(tp + tn) / len(y):.3f}  precision {tp / max(tp + fp, 1):.3f}  "
          f"recall {tp / max(tp + fn, 1):.3f}   (TP {tp} FP {fp} TN {tn} FN {fn})")
    dd = d.with_columns(pl.Series("ok", pred == y))
    print("    by scenario:", {r["scenario"]: round(r["ok"], 3) for r in
                                dd.group_by("scenario").agg(pl.col("ok").mean()).sort("scenario").iter_rows(named=True)})
    print("    by size:", {r["b"]: round(r["ok"], 3) for r in dd.with_columns(
        pl.col("messages").cut([1000, 10_000, 100_000], labels=["100-999", "1K-10K", "10K-100K", "100K+"])
        .cast(pl.Utf8).alias("b")).group_by("b").agg(pl.col("ok").mean()).sort("b").iter_rows(named=True)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-messages", type=int, default=24_000_000)
    ap.add_argument("--test-messages", type=int, default=8_000_000)
    ap.add_argument("--sets", type=int, default=4, help="training datasets (each its own writing style)")
    ap.add_argument("--max-group", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--tmp", default=None, help="folder for the temporary exports")
    ap.add_argument("--output", default=GROUP_MODEL_PATH)
    a = ap.parse_args()
    import lightgbm as lgb

    t0 = time.time()
    train = dataset(a.train_messages, a.sets, a.seed, a.max_group, a.tmp)
    test = dataset(a.test_messages, 2, a.seed + 1000, a.max_group, a.tmp)
    print(f"train {train.height:,} groups, test {test.height:,}  [{time.time() - t0:.0f}s]")
    Xtr, ytr = train.select(G_FEATURES).to_numpy().astype(float), train["is_echo"].to_numpy()
    Xte, yte = test.select(G_FEATURES).to_numpy().astype(float), test["is_echo"].to_numpy()

    params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "max_depth": 5,
              "min_child_samples": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "verbose": -1, "seed": a.seed}
    cv = lgb.cv(params, lgb.Dataset(Xtr, ytr, feature_name=G_FEATURES), 3000, nfold=5, stratified=True,
                seed=a.seed, callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = len(cv["valid binary_logloss-mean"])
    booster = lgb.train(params, lgb.Dataset(Xtr, ytr, feature_name=G_FEATURES), rounds)

    print("\nHELD-OUT (different seeds and writing styles), groups with 100+ messages and 5+ members:")
    agree = np.nan_to_num(test["agree_share"].to_numpy())
    best = max(np.linspace(0.5, 1, 101), key=lambda c: ((np.nan_to_num(train["agree_share"].to_numpy()) > c)
                                                        == train["is_echo"].to_numpy()).mean())
    report(f"agreement only (>{best:.2f})", yte, agree > best, test)
    prob, thr, _ = verdicts(test.select(G_FEATURES), None)
    report("fallback rule", yte, prob > thr, test)
    report("group model (LightGBM)", yte, booster.predict(Xte) > DECISION_THRESHOLD, test)
    gain = booster.feature_importance("gain")
    print("\ntop features:", [(f, round(g, 3)) for f, g in sorted(zip(G_FEATURES, gain / gain.sum()),
                                                                   key=lambda t: -t[1])[:12]])
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    booster.save_model(a.output)
    print(f"model saved to {a.output}  ({rounds} trees)  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
