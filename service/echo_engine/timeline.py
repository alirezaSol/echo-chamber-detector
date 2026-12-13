"""
Echo timeline: the ECHO INTENSITY of every chat group over time, time slot by time slot
(minute, hour or day) -- one line per group.

The value of a slot is the group model's echo score of that moment (0 to 1, the same
scale as echo_chamber_score; 0.5 is the decision line). The model sees the group's own
features (who answers whom, how dissent is treated, who keeps writing...), except the
agreement-polarity features, which are taken from the answers written in the slot:

  mean_w, var_w            mean and variance of the answers' polarity (-1 disagree .. +1 agree)
  agree_share, pos_share   share of answers that agree (weight > 0.1 / > 0)
  cue_agree_share, cue_disagree_share, negated_share, strong_share   as in groups.py

so the line shows when the group talked like an echo chamber and when it did not. Mean
polarity is the model's strongest feature, which is why it moves the score most.

"The answers written in the slot" are those of a short trailing window: the slot and the
slots just before it, as many as hold about WINDOW_ANSWERS answers on average for that
group, so one quiet hour does not swing the line; the values are also pulled toward the
group's own values when the window has few answers (PRIOR_ANSWERS pseudo-answers).

Slots whose window has no answers, and groups too small to judge, are null (no signal).
Reply threads have no time column, so they have no timeline.

Time unit: "minute", "hour", "day", or "auto": per group, the finest unit whose busy slots
hold on average at least MIN_MESSAGES_PER_SLOT messages and that gives at most MAX_SLOTS
slots from the group's first to its last message (otherwise "day").

Output (<anthology>_timeline.json): {"value": ..., "columns": ["time", "value", "messages"],
"groups": {group_id: {"unit", "recommended_unit", "slot_seconds", "start", "end",
"echo_chamber_score", "points": [[ISO time of the slot start (UTC), value, messages], ...]}}}
Only slots with at least one message are listed; the front end draws gaps as a flat line.
"""

from __future__ import annotations

import datetime as _dt
import json

import numpy as np
import polars as pl

UNITS = {"minute": 60, "hour": 3600, "day": 86400}
MIN_MESSAGES_PER_SLOT = 8
MAX_SLOTS = 3000
PRIOR_ANSWERS = 5.0
WINDOW_ANSWERS = 40             # each slot is judged on the answers of a trailing window of about this many
VALUE_NAME = "echo_intensity"
DECISION_LINE = 0.5

# slot-level versions of the polarity features (same thresholds as groups._group_pass)
_SLOT_FEATURES = {
    "agree_share": pl.col("w") > 0.1,
    "cue_agree_share": pl.col("w") >= 0.5,
    "cue_disagree_share": pl.col("w") <= -0.5,
    "negated_share": (pl.col("w") > -0.5) & (pl.col("w") < -0.1),
    "strong_share": pl.col("w").abs() > 0.3,
    "pos_share": pl.col("w") > 0,
}


def recommend_units(df: pl.DataFrame) -> pl.DataFrame:
    """df (group_id, ts) -> group_id, recommended_unit."""
    s = None
    for name, sec in UNITS.items():
        t = df.group_by("group_id").agg(
            (pl.len() / (pl.col("ts") // sec).n_unique()).alias(f"avg_{name}"),
            ((pl.col("ts").max() - pl.col("ts").min()) // sec + 1).alias(f"slots_{name}"))
        s = t if s is None else s.join(t, on="group_id")
    fits = lambda u: (pl.col(f"avg_{u}") >= MIN_MESSAGES_PER_SLOT) & (pl.col(f"slots_{u}") <= MAX_SLOTS)
    return s.select("group_id", pl.when(fits("minute")).then(pl.lit("minute"))
                    .when(fits("hour")).then(pl.lit("hour")).otherwise(pl.lit("day")).alias("recommended_unit"))


def compute_timelines(df: pl.DataFrame, feats: pl.DataFrame, model, unit: str = "auto") -> dict:
    """df: group_id, ts (unix seconds), w (answer weight; NaN/null when the message answers
    nothing). feats: group_id, analyzed (bool), echo_chamber_score and the G_FEATURES of
    each group (groups.group_features). model: the group LightGBM booster (None: no values).
    -> {group_id: timeline dict} (see module docstring)."""
    from echo_engine.groups import G_FEATURES
    unit = (unit or "auto").lower()
    if unit != "auto" and unit not in UNITS:
        raise ValueError(f"time unit must be auto, minute, hour or day, not {unit!r}")
    if df.height == 0:
        return {}
    m = df.select(pl.col("group_id").cast(pl.Utf8), pl.col("ts").cast(pl.Int64),
                  pl.col("w").cast(pl.Float64).fill_nan(None))
    g = recommend_units(m).with_columns(
        (pl.col("recommended_unit") if unit == "auto" else pl.lit(unit)).alias("unit"))
    g = g.with_columns(pl.col("unit").replace_strict(UNITS, return_dtype=pl.Int64).alias("sec"))
    span = m.group_by("group_id").agg(pl.col("ts").min().alias("t0"), pl.col("ts").max().alias("t1"))
    g = g.join(span, on="group_id")
    ans = pl.col("w").is_not_null()
    slots = (m.join(g.select("group_id", "sec"), on="group_id")
             .with_columns((pl.col("ts") // pl.col("sec") * pl.col("sec")).alias("slot"))
             .group_by("group_id", "slot").agg(
                 pl.len().alias("messages"), ans.sum().alias("n"),
                 pl.col("w").sum().alias("s1"), (pl.col("w") ** 2).sum().alias("s2"),
                 *[(e & ans).sum().alias("c_" + k) for k, e in _SLOT_FEATURES.items()])
             .sort("group_id", "slot"))
    slots = _trailing_window(slots)
    f = feats.select(pl.col("group_id").cast(pl.Utf8), "analyzed", "echo_chamber_score", *G_FEATURES)
    slots = slots.join(f, on="group_id", how="left")
    k = PRIOR_ANSWERS
    blend = lambda count, group_value: (pl.col(count) + k * group_value.fill_null(0.0)) / (pl.col("n") + k)
    gm, gv = pl.col("mean_w").fill_null(0.0), pl.col("var_w").fill_null(0.0)
    mean_s = (pl.col("s1") + k * gm) / (pl.col("n") + k)
    second = (pl.col("s2") + k * (gv + gm * gm)) / (pl.col("n") + k)
    slots = slots.with_columns(
        mean_s.alias("mean_w"), (second - mean_s * mean_s).clip(0.0).alias("var_w"),
        *[blend("c_" + key, pl.col(key)).alias(key) for key in _SLOT_FEATURES])
    usable = (pl.col("n") > 0) & pl.col("analyzed").fill_null(False)
    score = np.full(slots.height, np.nan)
    mask = slots.select(usable).to_series().to_numpy()
    if model is not None and mask.any():
        X = slots.filter(usable).select(G_FEATURES).to_numpy().astype(np.float64)
        score[mask] = model.predict(X)
    slots = slots.with_columns(
        pl.Series("value", np.round(score, 4)).fill_nan(None),
        pl.from_epoch("slot", time_unit="s").dt.strftime("%Y-%m-%dT%H:%M:%SZ").alias("time"))
    pts = {}
    for (gid,), part in slots.partition_by("group_id", as_dict=True, maintain_order=True).items():
        pts[gid] = [[t, v, int(n)] for t, v, n in zip(part["time"].to_list(), part["value"].to_list(),
                                                       part["messages"].to_list())]
    judged = f.filter(pl.col("analyzed").fill_null(False))            # too-small groups get no score
    whole = dict(zip(judged["group_id"].to_list(), judged["echo_chamber_score"].to_list()))
    out = {}
    for r in g.iter_rows(named=True):
        s = whole.get(r["group_id"])
        out[r["group_id"]] = {
            "unit": r["unit"], "recommended_unit": r["recommended_unit"], "slot_seconds": r["sec"],
            "start": _iso(r["t0"] // r["sec"] * r["sec"]), "end": _iso(r["t1"] // r["sec"] * r["sec"]),
            "echo_chamber_score": None if s is None or s != s else round(float(s), 4),
            "points": pts.get(r["group_id"], []),
        }
    return out


def _trailing_window(slots: pl.DataFrame) -> pl.DataFrame:
    """Replace each slot's answer sums by the sums over a trailing window of the group's
    slots: the slot and the ones before it, as many as hold WINDOW_ANSWERS answers on
    average for that group (at least one slot). Sorted by (group_id, slot)."""
    cols = ["n", "s1", "s2", *["c_" + k for k in _SLOT_FEATURES]]
    slots = slots.sort("group_id", "slot")
    per = slots.group_by("group_id", maintain_order=True).agg(pl.len().alias("k"), pl.col("n").sum().alias("a"))
    k = per["k"].to_numpy().astype(np.int64)
    win = np.maximum(1, np.ceil(WINDOW_ANSWERS * k / np.maximum(per["a"].to_numpy(), 1))).astype(np.int64)
    start = np.repeat(np.concatenate([[0], np.cumsum(k)[:-1]]), k)          # first row of each group
    idx = np.arange(slots.height)
    lo = np.maximum(start, idx - np.repeat(win, k) + 1)                        # first row of each window
    out = {}
    for c in cols:
        v = slots[c].fill_null(0).to_numpy().astype(np.float64)
        cs = np.concatenate([[0.0], np.cumsum(v)])
        out[c] = cs[idx + 1] - cs[lo]
    return slots.with_columns(pl.Series(c, out[c]) for c in cols)


def _iso(sec: int) -> str:
    return _dt.datetime.fromtimestamp(int(sec), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timeline_json(groups: dict, unit: str) -> dict:
    return {"value": VALUE_NAME, "unit_requested": unit, "decision_line": DECISION_LINE,
            "value_meaning": "echo intensity: the group model's echo-chamber score of each time slot (0 to 1; "
                             "0.5 = decision line): the group's own features with the agreement-polarity "
                             "features taken from the answers written in the slot",
            "columns": ["time", "value", "messages"], "groups": groups}


def write_timeline(path: str, groups: dict, unit: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(timeline_json(dict(sorted(groups.items())), unit), f, ensure_ascii=False)
