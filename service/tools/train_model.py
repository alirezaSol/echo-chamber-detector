"""
Train and benchmark the v2 echo-chamber model on random synthetic threads.

  1. Generate labelled threads (tools/generate_test_data.py) with different seeds and id
     styles for training and for a held-out test set.
  2. Compute the engine's thread features (exactly the service's code path).
  3. Compare, on threads of 5+ messages: the original rule (legacy mode), the v2 fallback
     rule, and the trained LightGBM model -- accuracy, precision, recall, by scenario and size.
  4. Save the model to models/echo_v2_model.txt.

    python3 tools/train_model.py                 # ~6M training messages
    python3 tools/train_model.py --train-rows 20000000 --test-rows 5000000

    # weights will come from an automatic agreement estimator that is right ~70% of the
    # time (3 classes): train on equally noisy weights -- clearly better than a model
    # trained on clean weights (79% vs 72% thread accuracy in our benchmark)
    python3 tools/train_model.py --agreement-accuracy 0.7
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import numpy as np
import polars as pl

sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_test_data import generate  # noqa: E402
from echo_engine.processor import EchoChamberProcessor  # noqa: E402
from echo_engine.v2 import (DECISION_THRESHOLD, DEFAULT_MODEL_PATH, RULE_THRESHOLD, TEXT_MODEL_PATH,  # noqa: E402
                            V2_FEATURES)


def simulate_estimator(path: str, accuracy: float, seed: int) -> None:
    """Rewrite the weight column as an imperfect agree / neutral / disagree estimator would:
    each reply keeps its class with probability `accuracy`, otherwise gets one of the two
    other classes (and a weight drawn from that class)."""
    df = pl.read_csv(path, schema_overrides={"source": pl.Utf8, "destination": pl.Utf8})
    w = df["weight"].to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    cls = np.where(w > 0.1, 2, np.where(w < -0.1, 0, 1))
    wrong = (rng.random(w.size) >= accuracy) & ~df["destination"].is_null().to_numpy()
    new = (cls + rng.integers(1, 3, w.size)) % 3
    fresh = np.select([new == 2, new == 0], [rng.uniform(0.2, 0.9, w.size), rng.uniform(-0.9, -0.2, w.size)],
                      rng.uniform(-0.1, 0.1, w.size))
    df.with_columns(pl.Series("weight", np.round(np.where(wrong, fresh, w), 3))).write_csv(path)


def dataset(rows: int, seed: int, styles, accuracy: float = 1.0, fmt: str = "weight") -> pl.DataFrame:
    tmp = tempfile.mkdtemp()
    parts = []
    for i, style in enumerate(styles):
        path = os.path.join(tmp, f"d{i}.csv")
        generate(path, rows // len(styles), None, None, style, seed + i, 200_000, fmt=fmt)
        if accuracy < 1.0:
            simulate_estimator(path, accuracy, seed + 100 + i)
        names, t, legacy = EchoChamberProcessor("x").thread_table(path)
        lab = pl.read_csv(path.rsplit(".", 1)[0] + ".labels.csv", schema_overrides={"root": pl.Utf8})
        legacy = legacy.select("cluster", pl.col("is_echo_chamber").alias("legacy_echo"))
        parts.append(t.join(legacy, left_on="c", right_on="cluster").join(lab, left_on="root_id", right_on="root"))
        os.remove(path)
    return pl.concat(parts, how="diagonal").filter(pl.col("n") >= 5)


def report(name: str, y: np.ndarray, pred: np.ndarray, d: pl.DataFrame) -> None:
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    tn, fn = int((~pred & ~y).sum()), int((~pred & y).sum())
    print(f"{name:22s} accuracy {(tp + tn) / len(y):.3f}  precision {tp / max(tp + fp, 1):.3f}  "
          f"recall {tp / max(tp + fn, 1):.3f}   (TP {tp} FP {fp} TN {tn} FN {fn})")
    dd = d.with_columns(pl.Series("ok", pred == y))
    print("    by scenario:", {r["scenario"]: round(r["ok"], 3) for r in
                                dd.group_by("scenario").agg(pl.col("ok").mean()).sort("scenario").iter_rows(named=True)})
    print("    by size:", {r["b"]: round(r["ok"], 3) for r in dd.with_columns(
        pl.col("n").cut([10, 50, 200], labels=["5-9", "10-49", "50-199", "200+"]).cast(pl.Utf8).alias("b"))
        .group_by("b").agg(pl.col("ok").mean()).sort("b").iter_rows(named=True)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-rows", type=int, default=6_000_000)
    ap.add_argument("--test-rows", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--output", default=None, help="default: models/echo_v2_model.txt (weight) or "
                                                    "models/echo_v2_text_model.txt (text)")
    ap.add_argument("--format", default="weight", choices=["weight", "text"],
                    help="text: train on generated Persian text scored by the keyword list (the model "
                         "the service uses for text input); weight: agreement given directly")
    ap.add_argument("--agreement-accuracy", type=float, default=1.0,
                    help="3-class accuracy of the agreement estimator that produces `weight` "
                         "(1.0 = perfect); train and test on weights with that much noise")
    a = ap.parse_args()
    import lightgbm as lgb

    t0 = time.time()
    a.output = a.output or (TEXT_MODEL_PATH if a.format == "text" else DEFAULT_MODEL_PATH)
    train = dataset(a.train_rows, a.seed, ["tweet", "mr", "snowflake", "hex"], a.agreement_accuracy, a.format)
    test = dataset(a.test_rows, a.seed + 1000, ["hex", "tweet"], a.agreement_accuracy, a.format)
    print(f"train {train.height:,} threads (5+ msgs), test {test.height:,}  [{time.time() - t0:.0f}s]")
    Xtr, ytr = train.select(V2_FEATURES).to_numpy().astype(float), train["is_echo"].to_numpy()
    Xte, yte = test.select(V2_FEATURES).to_numpy().astype(float), test["is_echo"].to_numpy()

    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "max_depth": 6,
              "min_child_samples": 30, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "verbose": -1, "seed": a.seed}
    cv = lgb.cv(params, lgb.Dataset(Xtr, ytr, feature_name=V2_FEATURES), 2000, nfold=5, stratified=True,
                seed=a.seed, callbacks=[lgb.early_stopping(80, verbose=False)])
    booster = lgb.train(params, lgb.Dataset(Xtr, ytr, feature_name=V2_FEATURES), len(cv["valid binary_logloss-mean"]))

    print("\nHELD-OUT (different seed and id styles), threads of 5+ messages:")
    report("original rule (legacy)", yte, test["legacy_echo"].to_numpy(), test)
    aar = np.nan_to_num(test["aar"].to_numpy()); sup = np.nan_to_num(test["dissent_suppression"].to_numpy())
    report("v2 fallback rule", yte, (aar - np.where(sup < 0, 0.2, 0.0)) >= RULE_THRESHOLD, test)
    report("v2 model (LightGBM)", yte, booster.predict(Xte) > DECISION_THRESHOLD, test)

    gain = booster.feature_importance("gain")
    print("\ntop features:", [(f, round(g, 3)) for f, g in sorted(zip(V2_FEATURES, gain / gain.sum()), key=lambda t: -t[1])[:10]])
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    booster.save_model(a.output)
    print(f"model saved to {a.output}  ({len(cv['valid binary_logloss-mean'])} trees)")


if __name__ == "__main__":
    main()
