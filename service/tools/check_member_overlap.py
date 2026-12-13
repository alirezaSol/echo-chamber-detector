"""
Do your chat exports share members? Run this on real exports before building anything
that links groups ("linked groups"): linking only works if the same person has the same
sender id in different groups.

Telegram user ids are global (user 123456789 is the same person in every group,
whichever account or crawler exported it) -- unless a crawler hashed or renumbered them,
or only kept display names. This tool reports:

  * how sender ids look (real Telegram ids vs. other/hashed strings),
  * how many senders appear in 2+ groups,
  * the group pairs that share the most members (shared / members of the smaller group).

    python3 tools/check_member_overlap.py --input exports/            # folder / .zip / .json
    python3 tools/check_member_overlap.py --input crawl.csv --pairs pairs.csv
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

import polars as pl

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from echo_engine import chat_export as tg  # noqa: E402
from echo_engine.groups import plan_groups  # noqa: E402

HUB_LIMIT = 50        # senders in more groups than this (bots, admins of networks) are left out of pair counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--pairs", default=None, help="write all group pairs with 3+ shared members to this CSV")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="overlap_")
    try:
        flat = None if tg.is_telegram_export(a.input) else tg.flat_columns(a.input)
        manifest, chats = (tg.ingest_exports(a.input, tmp) if flat is None else tg.ingest_flat(a.input, flat, tmp))
        groups = plan_groups(manifest, chats)
        g2c = groups.select("cluster", "group_id", "g").explode("g", empty_as_null=True)
        members = (pl.scan_parquet(manifest["part"].unique().to_list()).select("g", "sender")
                   .join(g2c.lazy(), on="g").select("group_id", "sender").unique().collect(engine="streaming"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    senders = members.group_by("sender").agg(pl.len().alias("groups"))
    real = senders.filter((pl.col("sender") > 0) & (pl.col("sender") < (1 << 61))).height
    print(f"groups: {groups.height:,}   distinct senders: {senders.height:,}")
    print(f"sender ids that look like real Telegram user ids: {real / max(senders.height, 1):.1%}"
          f"  (the rest: channels / hashed or other ids)")
    multi = senders.filter(pl.col("groups") >= 2)
    print(f"senders in 2+ groups: {multi.height:,} ({multi.height / max(senders.height, 1):.1%})"
          f"   in 5+: {senders.filter(pl.col('groups') >= 5).height:,}")
    size = members.group_by("group_id").agg(pl.len().alias("members"))
    keep = multi.filter(pl.col("groups") <= HUB_LIMIT).select("sender")
    m = members.join(keep, on="sender")
    pairs = (m.join(m, on="sender", suffix="_b").filter(pl.col("group_id") < pl.col("group_id_b"))
             .group_by("group_id", "group_id_b").agg(pl.len().alias("shared"))
             .join(size, on="group_id").join(size.rename({"group_id": "group_id_b", "members": "members_b"}),
                                               on="group_id_b")
             .with_columns((pl.col("shared") / pl.min_horizontal("members", "members_b")).alias("overlap"))
             .filter(pl.col("shared") >= 3).sort("overlap", descending=True))
    linked = pairs.filter(pl.col("overlap") >= 0.1)
    print(f"group pairs with 3+ shared members: {pairs.height:,};  with >= 10% of the smaller group shared: "
          f"{linked.height:,} (touching {pl.concat([linked['group_id'], linked['group_id_b']]).n_unique():,} groups)")
    if pairs.height:
        print(f"\ntop {min(a.top, pairs.height)} pairs:")
        print(pairs.head(a.top))
    if a.pairs:
        pairs.write_csv(a.pairs)
        print(f"all pairs written to {a.pairs}")
    print("\nVerdict:", "linking groups by shared members is possible" if linked.height else
          "groups barely share members -- linking them would not be meaningful")


if __name__ == "__main__":
    main()
