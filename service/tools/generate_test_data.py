"""
Random synthetic reply threads for testing and training the echo-chamber service.

Writes the service's input CSV (`source,destination,weight` -- a reply, the message it
replies to, and its agreement with it, -1..1) and the ground truth next to it in
<output>.labels.csv (one row per thread: root id, is_echo, scenario, size, depth).

Everything is random per run (seeded; the seed is printed):

  * sizes     -- like real reply data: many lone messages with no replies, most threads
                 small, a few huge (heavy-tailed); never round numbers;
  * shape     -- replies attach to the root or to recent messages, with a random depth
                 limit; in echo chambers disagreeing messages attract fewer replies;
  * scenario  -- echo chambers (label 1): `echo` (strong agreement, often growing with
                 depth) and `ignored_dissent` (some disagreement, but nobody answers it);
                 not echo chambers (label 0): `debate` (agreement and disagreement both
                 answered), `fight` (mostly disagreement, long back-and-forth chains),
                 `neutral` (weak, mixed signals), `mixed` (one branch agrees, another
                 argues); threads under 5 messages are never echo chambers;
  * weights   -- noisy agreement levels, rounded to 1, 2 or 3 decimals (or not at all);
  * ids       -- `tweet` (tweet_000701 / reply_tweet_000701_000002 -- note "reply_..."
                 sorts before "tweet_...", so the alphabetical "centre" is a reply),
                 `mr` (m12 / r12_3, the old generator), `snowflake` (19-digit numbers),
                 `hex` (random 16-character ids);
  * layout    -- root rows (with an empty destination) included or not; rows in thread
                 order or shuffled.

Groups of threads are generated and written in chunks, so any size fits in memory.

    python3 tools/generate_test_data.py --output data/edges.csv --rows 5000000
    python3 tools/generate_test_data.py --output x.csv --threads 2000 --id-style tweet --seed 7
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import polars as pl
from numba import njit

SCENARIOS = ["echo", "ignored_dissent", "debate", "fight", "neutral", "mixed"]
ECHO = {"echo", "ignored_dissent"}
ID_STYLES = ["tweet", "mr", "snowflake", "hex"]
CHUNK_ROWS = 2_000_000
MIN_ECHO_SIZE = 5


def not_round(x: int, rng) -> int:
    x = int(x)
    while x > 9 and x % 10 == 0:
        x += int(rng.integers(1, 10))
    return x


# ------------------------------------------------------------------ sizes
def draw_sizes(rng, rows: int | None, threads: int | None, max_thread: int) -> np.ndarray:
    """Heavy-tailed thread sizes: a share of lone messages, the rest log-normal."""
    lone = rng.uniform(0.25, 0.7)
    mu, sigma = rng.uniform(1.0, 3.2), rng.uniform(0.9, 1.9)
    out, total = [], 0
    while True:
        k = 200_000
        s = np.where(rng.random(k) < lone, 1, 1 + np.floor(rng.lognormal(mu, sigma, k))).astype(np.int64)
        s = np.minimum(s, max_thread)
        if threads is not None:
            out.append(s[:threads - sum(len(x) for x in out)])
            if sum(len(x) for x in out) >= threads:
                break
        else:
            cs = np.cumsum(s) + total
            cut = np.searchsorted(cs, rows)
            out.append(s[:cut + 1])
            total = int(cs[min(cut, k - 1)])
            if cut < k:
                break
    return np.concatenate(out)


# ------------------------------------------------------------------ thread shapes + agreement
@njit(cache=True)
def _grow(sizes, starts, p_agree, depth_gain, dissent_pull, p_root, p_recent, recent_w, max_depth,
          p_neutral, weak, mixed, seed):
    """Per message: local parent index and agreement with the parent (sequential inside a
    thread, because who gets replied to depends on earlier stances)."""
    np.random.seed(seed)
    total = starts[-1] + sizes[-1]
    parent = np.full(total, -1, np.int64)
    weight = np.zeros(total, np.float32)
    depth = np.zeros(total, np.int32)
    agree = np.ones(total, np.bool_)
    branch = np.zeros(total, np.int8)          # mixed threads: 0 = arguing branch, 1 = agreeing
    for t in range(sizes.size):
        base = starts[t]
        n = sizes[t]
        for i in range(1, n):
            par = 0
            for _try in range(4):
                if np.random.random() < p_root[t]:
                    cand = 0
                elif np.random.random() < p_recent[t]:
                    cand = max(0, i - 1 - np.random.randint(0, recent_w[t]))
                else:
                    cand = np.random.randint(0, i)
                if depth[base + cand] >= max_depth[t]:
                    cand = 0
                # messages that disagree attract fewer replies in echo chambers
                if cand > 0 and not agree[base + cand] and np.random.random() > dissent_pull[t]:
                    continue
                par = cand
                break
            j = base + i
            parent[j] = par
            depth[j] = depth[base + par] + 1
            pa = p_agree[t] + depth_gain[t] * depth[j]
            if mixed[t]:
                if par == 0:
                    branch[j] = 1 if np.random.random() < 0.5 else 0
                else:
                    branch[j] = branch[base + par]
                pa = 0.9 if branch[j] == 1 else 0.3
            pa = min(0.99, max(0.01, pa))
            a = np.random.random() < pa
            agree[j] = a
            if np.random.random() < p_neutral[t]:
                wv = (np.random.random() * 2 - 1) * 0.1
            else:
                mag = weak[t] + (1 - weak[t]) * np.random.random() ** 0.7
                wv = mag if a else -mag
            weight[j] = min(1.0, max(-1.0, wv))
    return parent, weight, depth


def thread_params(rng, scenarios: np.ndarray) -> dict:
    k = scenarios.size
    u = lambda lo, hi: rng.uniform(lo, hi, k)
    sc = scenarios
    p_agree = np.select([sc == "echo", sc == "ignored_dissent", sc == "debate", sc == "fight", sc == "neutral"],
                        [u(0.82, 0.97), u(0.7, 0.88), u(0.35, 0.65), u(0.1, 0.35), u(0.4, 0.6)], u(0.5, 0.6))
    return {
        "p_agree": p_agree,
        "depth_gain": np.where(sc == "echo", u(0.0, 0.04), np.where(sc == "fight", -u(0.0, 0.03), 0.0)),
        "dissent_pull": np.select([sc == "echo", sc == "ignored_dissent"], [u(0.05, 0.4), u(0.0, 0.08)], u(0.8, 1.0)),
        "p_root": np.where(sc == "fight", u(0.05, 0.25), u(0.2, 0.75)),
        "p_recent": np.where(sc == "fight", u(0.7, 0.95), u(0.2, 0.7)),
        "recent_w": rng.integers(2, 30, k),
        "max_depth": rng.integers(3, 45, k),
        "p_neutral": np.where(sc == "neutral", u(0.6, 0.9), u(0.03, 0.25)),
        "weak": np.where(sc == "neutral", u(0.0, 0.15), u(0.15, 0.5)),
        "mixed": sc == "mixed",
    }


# ------------------------------------------------------------------ ids
def make_ids(style: str, thread_no: np.ndarray, local: np.ndarray, rng) -> pl.Series:
    t = pl.Series(thread_no)
    i = pl.Series(local)
    if style == "tweet":
        tt = t.cast(pl.Utf8).str.zfill(6)
        reply = pl.select(pl.format("reply_tweet_{}_{}", tt, i.cast(pl.Utf8).str.zfill(6))).to_series()
        root = pl.select(pl.format("tweet_{}", tt)).to_series()
        return pl.select(pl.when(i == 0).then(root).otherwise(reply)).to_series()
    if style == "mr":
        reply = pl.select(pl.format("r{}_{}", t, i)).to_series()
        root = pl.select(pl.format("m{}", t)).to_series()
        return pl.select(pl.when(i == 0).then(root).otherwise(reply)).to_series()
    if style == "snowflake":
        base = 1_200_000_000_000_000_000 + thread_no.astype(np.int64) * 4_000_000_000
        return pl.Series(base + local.astype(np.int64) * 9_973 + rng.integers(0, 9_000, local.size)).cast(pl.Utf8)
    return pl.Series([f"{x:016x}" for x in rng.integers(0, 2**62, local.size, dtype=np.int64)])


# ------------------------------------------------------------------ text (Persian)
TOPIC = [
    "قیمت دلار امروز دوباره بالا رفت", "به نظرم این تصمیم دولت عجولانه بود", "بازار بورس این هفته خیلی نوسان داشت",
    "امسال تورم از پارسال هم بیشتر شده", "این فیلم جدید رو دیدید؟", "قطعی برق تو تهران زیاد شده",
    "تیم ملی بازی خوبی ارائه داد", "اجاره خونه ها واقعا سرسام آوره", "این قانون جدید به نفع مردمه",
    "کنکور امسال سخت تر از قبل بود", "قیمت بنزین قراره تغییر کنه", "اینترنت این روزا خیلی کنده",
    "مهاجرت جوونا داره بیشتر میشه", "این کتاب ارزش خوندن داره", "هوای تهران امروز خیلی آلوده ست",
    "مدیریت شهری باید پاسخگو باشه", "قیمت خودرو داخلی منطقی نیست", "این ویدیو رو حتما ببینید",
    "حقوق ها با هزینه ها جور در نمیاد", "سیاست خارجی باید عوض بشه", "یارانه ها باید هدفمند بشه",
    "این رستوران کیفیتش افت کرده", "قیمت طلا رکورد زد", "دانشگاه ها باید مستقل باشن",
]
FILLER = [
    "به نظر من", "راستش", "ببین", "خب", "واقعا", "یه چیزی بگم", "از تجربه خودم میگم", "تو محله ما هم",
    "دیروز تو اخبار دیدم", "همه دارن درباره ش حرف میزنن", "باید بیشتر بررسی بشه", "ولی خب", "حالا",
    "هر کسی یه نظری داره", "منبعش رو هم گذاشتن", "این موضوع مهمیه", "فکر کنم", "شاید",
]
AGREE_CUES_KNOWN = ["موافقم", "کاملا موافقم", "دقیقا", "درسته", "درست میگی", "حق با شماست", "همینطوره",
                    "دمت گرم", "آفرین", "صد در صد", "آره", "منم همینو میگم", "حرف حساب", "خوب گفتی", "👍", "💯"]
AGREE_CUES_UNKNOWN = ["باهات هم نظرم", "زدی تو خال", "حرفت به دلم نشست", "کاملا منطقیه", "منم تجربه مشابه دارم",
                      "دقیقا همین اتفاق برای منم افتاد" , "عین حقیقته"]
DISAGREE_CUES_KNOWN = ["موافق نیستم", "مخالفم", "قبول ندارم", "اینطور نیست", "اشتباهه", "دروغه", "چرت",
                       "مزخرف", "شایعه", "این چه حرفیه", "چی میگی", "نخیر", "👎"]
DISAGREE_CUES_UNKNOWN = ["این حرفا چیه", "از کجا آوردی", "کی همچین چیزی گفته", "بی پایه ست",
                         "منطقی نیست", "اصلا ربطی نداره", "خودتم میدونی که اینطوری نمیشه"]
NEG_CLAUSES = ["ولی اینطوری نمیشه", "به نظرم نباید اینکارو کرد", "هیچ فایده ای نداره", "نمیدونم چرا",
               "اینو قبول نمیکنم", "این راهش نیست"]
SARCASM = ["آره حتما 🙄", "دقیقا، مخصوصا اون قسمتش 😂", "آفرین به این همه نبوغ"]


def make_texts(weight: np.ndarray, is_root: np.ndarray, rng, prof: dict) -> pl.Series:
    """One Persian message per row whose wording follows its true agreement with the
    parent (weight): cue phrases only part of the time, some cues the keyword list knows
    and some it doesn't, a little sarcasm, more negation in disagreements, and the usual
    spelling variants (Arabic ي/ك, half-space vs space)."""
    n = weight.size
    cls = np.where(weight > 0.1, 2, np.where(weight < -0.1, 0, 1))
    u = rng.random((5, n))
    pick = lambda arr: pl.Series(np.array(arr, dtype=object)[rng.integers(0, len(arr), n)].astype(str))
    agree_cue = pl.select(pl.when(pl.Series(u[1] < prof["known_share"])).then(pick(AGREE_CUES_KNOWN))
                          .otherwise(pick(AGREE_CUES_UNKNOWN))).to_series()
    dis_cue = pl.select(pl.when(pl.Series(u[1] < prof["known_share"])).then(pick(DISAGREE_CUES_KNOWN))
                        .otherwise(pick(DISAGREE_CUES_UNKNOWN))).to_series()
    p_cue = prof["p_cue"]
    noise = prof["p_wrong"]
    # which cue (if any) each message carries
    which = np.select(
        [is_root,
         (cls == 2) & (u[0] < p_cue), (cls == 2) & (u[0] < p_cue + noise),
         (cls == 0) & (u[0] < p_cue), (cls == 0) & (u[0] < p_cue + noise / 2), (cls == 0) & (u[0] < p_cue + noise),
         (cls == 1) & (u[0] < noise), (cls == 1) & (u[0] < 2 * noise)],
        [0, 1, 2, 2, 3, 1, 1, 2], 0)                       # 0 none, 1 agree, 2 disagree, 3 sarcasm
    cue = pl.select(pl.when(pl.Series(which == 1)).then(agree_cue)
                    .when(pl.Series(which == 2)).then(dis_cue)
                    .when(pl.Series(which == 3)).then(pick(SARCASM))
                    .otherwise(pl.lit(""))).to_series()
    p_neg = np.where(cls == 0, prof["p_neg_dis"], prof["p_neg_other"])
    neg = pl.select(pl.when(pl.Series((u[2] < p_neg) & ~is_root)).then(pick(NEG_CLAUSES))
                    .otherwise(pl.lit(""))).to_series()
    body = pl.select(pl.when(pl.Series(is_root | (u[3] < 0.5))).then(pick(TOPIC)).otherwise(pick(FILLER))).to_series()
    cue_first = pl.Series(u[4] < 0.5)
    df = pl.DataFrame({"b": body, "c": cue, "g": neg, "f": cue_first})
    text = df.select(pl.when(pl.col("f")).then(pl.concat_str(["c", "b", "g"], separator=" "))
                     .otherwise(pl.concat_str(["b", "g", "c"], separator=" ")).str.strip_chars()
                     .str.replace_all("  +", " ")).to_series()
    variant = rng.random(n)
    text = pl.select(pl.when(pl.Series(variant < prof["arabic_letters"]))
                     .then(text.str.replace_all("ی", "ي").str.replace_all("ک", "ك"))
                     .when(pl.Series(variant < prof["arabic_letters"] + 0.15))
                     .then(text.str.replace_all("می ", "می\u200c"))
                     .otherwise(text)).to_series()
    return text


def text_profile(rng) -> dict:
    """How people write in this dataset (random per dataset)."""
    return {"p_cue": float(rng.uniform(0.35, 0.65)), "p_wrong": float(rng.uniform(0.04, 0.12)),
            "known_share": float(rng.uniform(0.6, 0.85)), "p_neg_dis": float(rng.uniform(0.25, 0.5)),
            "p_neg_other": float(rng.uniform(0.05, 0.15)), "arabic_letters": float(rng.uniform(0.0, 0.1))}


# ------------------------------------------------------------------ main
def generate(output: str, rows: int | None, threads: int | None, echo_rate: float | None, id_style: str,
             seed: int | None, max_thread: int, progress=None, fmt: str = "text") -> dict:
    """fmt "text": columns source, destination, text (the service computes agreement from
    the Persian text); "weight": source, destination, weight (agreement given directly)."""
    seed = seed if seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    rng = np.random.default_rng(seed)
    echo_rate = echo_rate if echo_rate is not None else float(rng.uniform(0.3, 0.6))
    style = str(rng.choice(ID_STYLES)) if id_style == "random" else id_style
    decimals = int(rng.choice([1, 2, 3, -1]))           # -1 = not rounded
    root_rows = bool(rng.random() < 0.6)
    shuffle = bool(rng.random() < 0.5)
    prof = text_profile(rng)
    sizes = draw_sizes(rng, rows, threads, max_thread)
    sizes = np.array([not_round(s, rng) if s > 9 else s for s in sizes]) if sizes.size < 2_000_000 else sizes
    big = sizes >= MIN_ECHO_SIZE
    is_echo = big & (rng.random(sizes.size) < echo_rate)
    # scenario per thread as a small code (names only per chunk: keeps memory ~25 B/thread)
    names = np.array(SCENARIOS + ["small"])
    other = rng.choice(np.array([2, 3, 4, 5], np.int8), sizes.size, p=[0.35, 0.2, 0.3, 0.15])
    scen = np.where(is_echo, rng.choice(np.array([0, 1], np.int8), sizes.size, p=[0.6, 0.4]), other)
    scen = np.where(big, scen, np.int8(6)).astype(np.int8)
    del other
    thread_no = rng.permutation(sizes.size) + int(rng.integers(1, 9_000))
    total = int(sizes.sum())
    t0, written, first = time.time(), 0, True
    label_path = output.rsplit(".", 1)[0] + ".labels.csv"
    os.makedirs(os.path.dirname(os.path.abspath(output)) or ".", exist_ok=True)
    with open(output, "wb") as f, open(label_path, "wb") as lf:
        a = 0
        while a < sizes.size:
            b = a
            acc = 0
            while b < sizes.size and (acc < CHUNK_ROWS or b == a):
                acc += sizes[b]
                b += 1
            sz = sizes[a:b]
            starts = np.r_[0, np.cumsum(sz)[:-1]]
            p = thread_params(rng, names[scen[a:b]])
            parent, weight, depth = _grow(sz, starts, p["p_agree"], p["depth_gain"], p["dissent_pull"],
                                          p["p_root"], p["p_recent"], p["recent_w"].astype(np.int64),
                                          p["max_depth"].astype(np.int64), p["p_neutral"], p["weak"],
                                          p["mixed"], int(rng.integers(0, 2**31)))
            tid = np.repeat(np.arange(a, b), sz)
            local = np.arange(sz.sum()) - np.repeat(starts, sz)
            ids = make_ids(style, thread_no[tid], local, rng)
            parent_global = np.where(parent >= 0, np.repeat(starts, sz) + parent, -1)
            w = weight.astype(np.float64) if decimals < 0 else np.round(weight.astype(np.float64), decimals)
            df = pl.DataFrame({"source": ids, "destination": ids.gather(np.maximum(parent_global, 0)),
                               "weight": w, "_root": parent_global < 0})
            if fmt == "text":
                df = df.with_columns(text=make_texts(weight.astype(np.float64), parent_global < 0, rng, prof))
            if not root_rows:
                df = df.filter(~pl.col("_root"))
            else:
                df = df.with_columns(pl.when(pl.col("_root")).then(pl.lit(None)).otherwise(pl.col("destination"))
                                     .alias("destination"),
                                     pl.when(pl.col("_root")).then(0.0).otherwise(pl.col("weight")).alias("weight"))
            if shuffle:
                df = df.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(0, 2**31)))
            df = df.drop("_root")
            df = df.drop("weight") if fmt == "text" else df
            df.write_csv(f, include_header=first)
            first = False
            roots = ids.gather(starts)
            maxd = np.maximum.reduceat(depth, starts) if depth.size else depth
            pl.DataFrame({"root": roots, "is_echo": is_echo[a:b], "scenario": names[scen[a:b]],
                          "size": sz, "max_depth": maxd}).write_csv(lf, include_header=a == 0)
            del df, ids, parent, weight, depth
            written += int(sz.sum())
            if progress:
                progress(written, total)
            a = b
    return {"output": output, "seed": seed, "threads": int(sizes.size), "messages": total,
            "echo_threads": int(is_echo.sum()), "threads_5plus": int(big.sum()), "id_style": style,
            "format": fmt, **({"text_profile": {k: round(v, 3) for k, v in prof.items()}} if fmt == "text" else {}),
            "decimals": decimals, "root_rows": root_rows, "shuffled": shuffle,
            "largest_thread": int(sizes.max()), "seconds": round(time.time() - t0, 1),
            "file_mb": round(os.path.getsize(output) / 1e6, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--rows", type=int, help="approximate number of messages (default: random 0.5M-3M)")
    g.add_argument("--threads", type=int, help="number of threads instead of --rows")
    ap.add_argument("--echo-rate", type=float, default=None, help="share of 5+ message threads that are echo chambers (default random 0.3-0.6)")
    ap.add_argument("--id-style", default="random", choices=["random", *ID_STYLES])
    ap.add_argument("--max-thread", type=int, default=500_000, help="largest possible thread")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--format", default="text", choices=["text", "weight"],
                    help="text (default): Persian message text, agreement computed by the service; "
                         "weight: the agreement number itself (the original input contract)")
    a = ap.parse_args()
    rows = a.rows
    if rows is None and a.threads is None:
        rows = int(np.random.default_rng(a.seed).integers(500_000, 3_000_000))

    def show(done, total):
        print(f"\r  {done:,} / {total:,} messages", end="", file=sys.stderr)

    info = generate(a.output, rows, a.threads, a.echo_rate, a.id_style, a.seed, a.max_thread, show, a.format)
    print(file=sys.stderr)
    print(info)


if __name__ == "__main__":
    main()
