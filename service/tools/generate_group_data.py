"""
Random synthetic chat groups as Telegram Desktop JSON exports, for testing and training
the group mode of the echo-chamber service.

Writes <output>/ChatExport_<n>/result.json (one per chat, Telegram's own layout) and the
ground truth <output>.labels.csv (group_id, is_echo, scenario, messages, members).

Each group is a simulated conversation, message by message:
  * members with a side (+1 majority / -1 minority / 0 no opinion) and very unequal
    activity; time with bursts and long pauses (new conversations);
  * most messages are not replies -- they answer the previous message; some are explicit
    replies (reply_to_message_id) to a recent message; the share differs per group;
  * the wording follows the agreement with what is answered (Persian cue phrases part of
    the time, some the keyword list knows and some it doesn't, negations, sarcasm --
    the same text model as tools/generate_test_data.py).

Scenarios (label 1 = echo chamber):
  echo             (1) big majority; dissent is attacked or ignored, followed by silence;
                       dissenters fade out
  ignored_dissent  (1) dissent mostly ignored (topic changes, silence), dissenters leave
  friendly         (0) mostly agreement too, but dissent is answered, sometimes accepted,
                       and dissenters stay -- the hard negative
  debate           (0) two sides of similar size, both answered
  fight            (0) two sides, mostly disagreement, many explicit replies
  neutral          (0) chat without much stance
Groups under 100 messages or 5 members get scenario "small" (never an echo chamber).

Realistic export details: service messages (joins), photos with empty text, text in the
list form (links, bold), escaped quotes and newlines, some exports compact (no
indentation), and a few chats exported twice by different "crawlers" with overlapping
periods (the service must count those messages once).

    python3 tools/generate_group_data.py --output data/groups --messages 2000000
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import polars as pl
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_test_data import make_texts, text_profile  # noqa: E402

SCENARIOS = ["echo", "ignored_dissent", "friendly", "debate", "fight", "neutral", "small"]
ECHO = {"echo", "ignored_dissent"}
MIN_MESSAGES, MIN_MEMBERS = 100, 5
CHUNK = 2_000_000


def draw_sizes(rng, total: int, max_group: int) -> np.ndarray:
    out, acc = [], 0
    while acc < total:
        s = np.clip(np.exp(rng.normal(np.log(2500), 1.6, 10_000)), 20, max_group).astype(np.int64)
        cs = np.cumsum(s) + acc
        cut = int(np.searchsorted(cs, total))
        out.append(s[:cut + 1])
        acc = int(cs[min(cut, s.size - 1)])
    return np.concatenate(out)


def group_params(rng, sc: np.ndarray) -> dict:
    k = sc.size
    u = lambda lo, hi: rng.uniform(lo, hi, k)
    sel = lambda **v: np.select([sc == s for s in v], list(v.values()), 0.0)
    return {
        "majority": sel(echo=u(0.82, 0.97), ignored_dissent=u(0.75, 0.92), friendly=u(0.75, 0.92),
                        debate=u(0.45, 0.65), fight=u(0.45, 0.6), neutral=u(0.5, 0.9), small=u(0.5, 0.95)),
        "p_stance": sel(echo=u(0.5, 0.9), ignored_dissent=u(0.5, 0.9), friendly=u(0.5, 0.9), debate=u(0.5, 0.9),
                        fight=u(0.6, 0.95), neutral=u(0.08, 0.3), small=u(0.3, 0.9)),
        "p_same": sel(echo=u(0.75, 0.97), ignored_dissent=u(0.7, 0.95), friendly=u(0.7, 0.95), debate=u(0.6, 0.9),
                      fight=u(0.4, 0.75), neutral=u(0.5, 0.8), small=u(0.5, 0.9)),
        "p_attack": sel(echo=u(0.3, 0.85), ignored_dissent=u(0.03, 0.25), friendly=u(0.25, 0.55),
                        debate=u(0.45, 0.75), fight=u(0.7, 0.95), neutral=u(0.3, 0.6), small=u(0.2, 0.8)),
        "p_open": sel(echo=u(0.0, 0.04), ignored_dissent=u(0.0, 0.04), friendly=u(0.12, 0.35), debate=u(0.08, 0.25),
                      fight=u(0.0, 0.08), neutral=u(0.05, 0.2), small=u(0.0, 0.2)),
        "p_ignore": sel(echo=u(0.25, 0.65), ignored_dissent=u(0.6, 0.92), friendly=u(0.0, 0.12), debate=u(0.0, 0.1),
                        fight=u(0.0, 0.06), neutral=u(0.05, 0.25), small=u(0.0, 0.5)),
        "silence": sel(echo=u(1.5, 5.0), ignored_dissent=u(2.0, 6.0), friendly=u(0.7, 1.4), debate=u(0.7, 1.3),
                       fight=u(0.5, 1.0), neutral=u(0.8, 1.6), small=u(0.7, 3.0)),
        "p_exit": sel(echo=u(0.05, 0.35), ignored_dissent=u(0.05, 0.35), friendly=u(0.0, 0.015),
                      debate=u(0.0, 0.015), fight=u(0.0, 0.03), neutral=u(0.0, 0.02), small=u(0.0, 0.2)),
        "pull_dis": sel(echo=u(0.05, 0.4), ignored_dissent=u(0.0, 0.15), friendly=u(0.7, 1.0), debate=u(0.8, 1.0),
                        fight=u(0.9, 1.0), neutral=u(0.6, 1.0), small=u(0.2, 1.0)),
        "p_explicit": np.where(sc == "fight", u(0.2, 0.55), u(0.04, 0.4)),
        "recent": rng.integers(2, 25, k).astype(np.int64),
        "base_gap": np.exp(u(np.log(8), np.log(900))),
        "p_break": u(0.005, 0.05),
        "alpha": u(0.6, 1.5),
    }


@njit(cache=True)
def _simulate(sizes, starts, mem_n, mem_off, side, cumact, P, seed):
    """-> per message: sender (local), time offset, explicit target (local, -1),
    weight vs. what it answers, and whether it is a fresh (cue-less) message."""
    np.random.seed(seed)
    total = starts[-1] + sizes[-1]
    sender = np.zeros(total, np.int64)
    t = np.zeros(total, np.float64)
    target = np.full(total, -1, np.int64)
    weight = np.zeros(total, np.float64)
    fresh = np.zeros(total, np.bool_)
    for g in range(sizes.size):
        base = starts[g]
        n = sizes[g]
        mo = mem_off[g]
        M = mem_n[g]
        maj, p_stance, p_same, p_attack = P[g, 0], P[g, 1], P[g, 2], P[g, 3]
        p_open, p_ignore, silence, p_exit = P[g, 4], P[g, 5], P[g, 6], P[g, 7]
        pull_dis, p_explicit, recent, base_gap, p_break = P[g, 8], P[g, 9], int(P[g, 10]), P[g, 11], P[g, 12]
        dead = np.zeros(M, np.bool_)
        alive = M
        stance = np.zeros(n, np.int8)            # +1 / -1 side the message speaks for, 0 none
        clock = 0.0
        for i in range(n):
            j = base + i
            # sender by activity, skipping members who left
            s = 0
            for _ in range(20):
                r = np.random.random() * cumact[mo + M - 1]
                lo = 0
                hi = M - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cumact[mo + mid] < r:
                        lo = mid + 1
                    else:
                        hi = mid
                s = lo
                if not dead[s]:
                    break
            sender[j] = s
            a = side[mo + s]
            gap = np.random.exponential(base_gap)
            # what does it answer?
            prev = i - 1
            while prev >= 0 and sender[base + prev] == s and i - prev < 30:
                prev -= 1
            if i == 0 or prev < 0 or np.random.random() < p_break:
                fresh[j] = True
                gap = np.random.exponential(base_gap * 200)
                clock += gap
                t[j] = clock
                stance[i] = a if np.random.random() < p_stance else 0
                continue
            tgt = prev
            explicit = False
            if np.random.random() < p_explicit:
                cand = i - 1 - np.random.randint(0, min(recent, i))
                if sender[base + cand] != s:
                    tgt = cand
                    explicit = True
            tb = side[mo + sender[base + tgt]]
            dissent_target = stance[tgt] != 0 and tb != 0 and a != 0 and tb != a and maj > 0.66 and tb < 0
            if dissent_target and np.random.random() > pull_dis:
                # the majority does not take it up: a fresh message after a pause
                if explicit:
                    explicit = False
                if np.random.random() < p_ignore:
                    fresh[j] = True
                    clock += gap * silence
                    t[j] = clock
                    stance[i] = a if np.random.random() < p_stance else 0
                    if np.random.random() < p_exit and alive > 3:
                        dead[sender[base + tgt]] = True
                        alive -= 1
                    continue
            if explicit:
                target[j] = base + tgt
            clock += gap
            t[j] = clock
            x = 0.0
            if a != 0 and tb != 0 and np.random.random() < p_stance:
                if a == tb:
                    x = 1.0 if np.random.random() < p_same else 0.0
                elif a > 0 and tb < 0 and maj > 0.66:          # the majority answers dissent
                    u = np.random.random()
                    if u < p_attack:
                        x = -1.0
                        if np.random.random() < p_exit and alive > 3:
                            dead[sender[base + tgt]] = True
                            alive -= 1
                    elif u < p_attack + p_open:
                        x = 1.0
                elif a < 0 and maj > 0.66:                       # dissent
                    x = -1.0 if np.random.random() < 0.75 else 0.0
                else:                                            # balanced sides
                    u = np.random.random()
                    x = -1.0 if u < p_attack else (1.0 if u < p_attack + p_open else 0.0)
            if x != 0.0:
                stance[i] = a
                weight[j] = x * (0.2 + 0.8 * np.random.random() ** 0.7)
            else:
                weight[j] = (np.random.random() * 2 - 1) * 0.1
    return sender, t, target, weight, fresh


def _escape(s: pl.Expr) -> pl.Expr:
    return s.str.replace_all("\\", "\\\\", literal=True).str.replace_all('"', '\\"', literal=True) \
        .str.replace_all("\n", "\\n", literal=True)


def _fmt(template: str, *args) -> pl.Expr:
    """pl.format with literal JSON braces ("{}" stays a placeholder)."""
    t = template.replace("{}", "\0").replace("{", "{{").replace("}", "}}").replace("\0", "{}")
    return pl.format(t, *args)


def message_json(df: pl.DataFrame) -> pl.Series:
    """Telegram Desktop's layout for each message (one string per message)."""
    date = pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m-%dT%H:%M:%S")
    text = _escape(pl.col("text"))
    head = _fmt('  {\n   "id": {},\n   "type": "message",\n   "date": "{}",\n   "date_unixtime": "{}",\n'
                     '   "from": "{}",\n   "from_id": "user{}",\n', "id", date, "ts", "name", "uid")
    reply = pl.when(pl.col("reply") >= 0).then(_fmt('   "reply_to_message_id": {},\n', "reply")).otherwise(pl.lit(""))
    plain = _fmt('   "text": "{}",\n   "text_entities": [\n    {\n     "type": "plain",\n     "text": "{}"\n'
                      '    }\n   ]\n  }', text, text)
    link = _fmt('   "text": [\n    "{} ",\n    {\n     "type": "link",\n     "text": "https://t.me/c/{}"\n    }\n'
                     '   ],\n   "text_entities": [\n    {\n     "type": "plain",\n     "text": "{} "\n    },\n    {\n'
                     '     "type": "link",\n     "text": "https://t.me/c/{}"\n    }\n   ]\n  }', text, "id", text, "id")
    photo = _fmt('   "photo": "(File not included. Change data exporting settings to download.)",\n'
                      '   "width": 1280,\n   "height": 720,\n   "text": "{}",\n   "text_entities": []\n  }', pl.lit(""))
    service = _fmt('  {\n   "id": {},\n   "type": "service",\n   "date": "{}",\n   "date_unixtime": "{}",\n'
                        '   "actor": "{}",\n   "actor_id": "user{}",\n   "action": "join_group_by_link",\n'
                        '   "inviter": "Group",\n   "text": "",\n   "text_entities": []\n  }', "id", date, "ts", "name", "uid")
    body = (pl.when(pl.col("kind") == 1).then(link).when(pl.col("kind") == 2).then(photo).otherwise(plain))
    return df.select(pl.when(pl.col("kind") == 3).then(service).otherwise(pl.concat_str([head, reply, body]))
                     .alias("x"))["x"]


def write_export(path: str, group_id: int, name: str, lines: pl.Series, compact: bool):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if compact:
        lines = lines.str.replace_all(r"\n\s*", "")
    head = f'{{\n "name": "{name}",\n "type": "public_supergroup",\n "id": {group_id},\n "messages": [\n'
    with open(path, "wb") as f:
        f.write((f'{{"name":"{name}","type":"public_supergroup","id":{group_id},"messages":[' if compact else head).encode())
        if lines.len():
            pl.DataFrame({"x": lines}).write_csv(f, include_header=False, quote_style="never",
                                                 line_terminator=",\n" if not compact else ",")
            f.seek(-2 if not compact else -1, 2)
            f.truncate()
        f.write(b"\n ]\n}\n" if not compact else b"]}")


def generate(output: str, messages: int, seed: int | None, max_group: int = 2_000_000, echo_rate=None,
             progress=None) -> dict:
    seed = seed if seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    rng = np.random.default_rng(seed)
    echo_rate = echo_rate if echo_rate is not None else float(rng.uniform(0.3, 0.6))
    prof = text_profile(rng)
    sizes = draw_sizes(rng, messages, max_group)
    k = sizes.size
    members = np.clip(np.round(sizes / rng.uniform(4, 40, k)), 3, 20_000).astype(np.int64)
    members = np.minimum(members, np.maximum(3, sizes // 2))
    big = (sizes >= MIN_MESSAGES) & (members >= MIN_MEMBERS)
    is_echo = big & (rng.random(k) < echo_rate)
    scen = np.where(is_echo, rng.choice(["echo", "ignored_dissent"], k, p=[0.6, 0.4]),
                    rng.choice(["friendly", "debate", "fight", "neutral"], k, p=[0.35, 0.3, 0.15, 0.2]))
    scen = np.where(big, scen, "small")
    group_ids = np.unique(rng.integers(1_000_000_000, 9_999_999_999, k + 1000))
    group_ids = rng.permutation(group_ids)[:k]
    shared_pool = rng.integers(10_000_000, 7_000_000_000, 200_000)
    os.makedirs(output, exist_ok=True)
    label_path = output.rstrip("/") + ".labels.csv"
    t0, written, files = time.time(), 0, 0
    with open(label_path, "w") as lf:
        lf.write("group_id,is_echo,scenario,messages,members\n")
        a = 0
        while a < k:
            b, acc = a, 0
            while b < k and (acc < CHUNK or b == a):
                acc += sizes[b]
                b += 1
            sz, mn, sc = sizes[a:b], members[a:b], scen[a:b]
            starts = np.r_[0, np.cumsum(sz)[:-1]].astype(np.int64)
            mem_off = np.r_[0, np.cumsum(mn)[:-1]].astype(np.int64)
            p = group_params(rng, sc)
            side = np.where(rng.random(int(mn.sum())) < np.repeat(p["majority"], mn), 1, -1).astype(np.int64)
            side = np.where(rng.random(side.size) < 0.1, 0, side)
            act = rng.random(side.size) ** -np.repeat(p["alpha"], mn) + 0.0
            cumact = np.empty_like(act)
            for g in range(sz.size):
                cumact[mem_off[g]:mem_off[g] + mn[g]] = np.cumsum(act[mem_off[g]:mem_off[g] + mn[g]])
            P = np.column_stack([p[c] for c in ["majority", "p_stance", "p_same", "p_attack", "p_open", "p_ignore",
                                                "silence", "p_exit", "pull_dis", "p_explicit"]]
                                + [p["recent"].astype(float), p["base_gap"], p["p_break"]])
            sender, t, target, weight, fresh = _simulate(sz, starts, mn, mem_off, side, cumact, P,
                                                         int(rng.integers(0, 2**31)))
            n = int(sz.sum())
            grp = np.repeat(np.arange(sz.size), sz)
            local = np.arange(n) - starts[grp]
            # message ids with gaps (service messages, deleted ones) + a few join messages
            step = 1 + (rng.random(n) < 0.05).astype(np.int64)
            ids = np.cumsum(step) - np.repeat(np.cumsum(step)[starts] - step[starts], sz)
            start_ts = rng.integers(1_600_000_000, 1_720_000_000, sz.size)
            ts = (start_ts[grp] + t).astype(np.int64)
            uid_pool = np.where(rng.random(side.size) < 0.15, rng.choice(shared_pool, side.size),
                                rng.integers(10_000_000, 7_000_000_000, side.size))
            uid = uid_pool[mem_off[grp] + sender]
            reply = np.where(target >= 0, ids[np.maximum(target, 0)], -1)
            text = make_texts(weight, fresh, rng, prof)
            extra = rng.random(n)
            text = pl.select(pl.when(pl.Series(extra < 0.01)).then(text + ' گفت "قبول نیست" \\ ')
                             .when(pl.Series(extra < 0.02)).then(text + "\nخط دوم").otherwise(text)).to_series()
            kind = rng.choice(4, n, p=[0.93, 0.04, 0.025, 0.005])
            df = pl.DataFrame({"g": grp, "id": ids, "ts": ts, "uid": uid, "reply": reply, "text": text,
                               "kind": kind, "name": pl.Series(np.char.add("کاربر ", (sender % 997).astype(str)))})
            lines = message_json(df)
            del df, text
            for g in range(sz.size):
                gi = a + g
                gl = lines.slice(int(starts[g]), int(sz[g]))
                name = f"گروه {gi % 1000}"
                compact = rng.random() < 0.1
                if rng.random() < 0.03 and sz[g] >= 50:             # exported twice, overlapping
                    cut1, cut2 = int(sz[g] * 0.7), int(sz[g] * 0.4)
                    write_export(os.path.join(output, f"ChatExport_{gi:06d}", "result.json"), group_ids[gi], name,
                                 gl.slice(0, cut1), compact)
                    write_export(os.path.join(output, f"ChatExport_{gi:06d}_b", "result.json"), group_ids[gi], name,
                                 gl.slice(cut2, int(sz[g]) - cut2), not compact)
                    files += 2
                else:
                    write_export(os.path.join(output, f"ChatExport_{gi:06d}", "result.json"), group_ids[gi], name,
                                 gl, compact)
                    files += 1
                real = np.unique(sender[starts[g]:starts[g] + sz[g]]).size
                lf.write(f"{group_ids[gi]},{str(bool(is_echo[gi])).lower()},{sc[g]},{sz[g]},{real}\n")
            written += n
            if progress:
                progress(written, int(sizes.sum()))
            a = b
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(output) for f in fs)
    return {"output": output, "labels": label_path, "seed": seed, "groups": int(k), "messages": int(sizes.sum()),
            "files": files, "echo_groups": int(is_echo.sum()), "analyzable_groups": int(big.sum()),
            "largest_group": int(sizes.max()), "text_profile": {k_: round(v, 3) for k_, v in prof.items()},
            "seconds": round(time.time() - t0, 1), "export_gb": round(size / 1e9, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="folder for the ChatExport_* folders")
    ap.add_argument("--messages", type=int, default=2_000_000)
    ap.add_argument("--max-group", type=int, default=2_000_000)
    ap.add_argument("--echo-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    def show(done, total):
        print(f"\r  {done:,} / {total:,} messages", end="", file=sys.stderr)
    info = generate(a.output, a.messages, a.seed, a.max_group, a.echo_rate, show)
    print(file=sys.stderr)
    print(info)


if __name__ == "__main__":
    main()
