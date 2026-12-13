"""
A short Persian paragraph for every thread / group that was judged (mode v2): what it
contains, how much agreement there is, how disagreement is treated, and the verdict.
Written to <anthology>_reports.json ({"<cluster>": "<paragraph>", ...}); the nodes and
metrics files are not changed.

Everything is built with vectorized Polars string expressions (no per-row Python), so it
keeps up with the rest of the pipeline at any size.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from echo_engine.legacy_metrics import MIN_ECHO_SIZE
from echo_engine.writer import _JsonLinesWriter

_FA_DIGITS = ["۰", "۱", "۲", "۳", "۴", "۵", "۶", "۷", "۸", "۹"]


def _fa(expr: pl.Expr) -> pl.Expr:
    """ASCII digits, ',' and '.' -> Persian digits, Persian thousands and decimal signs."""
    return expr.str.replace_many([str(i) for i in range(10)] + [",", "."], _FA_DIGITS + ["٬", "٫"])


def _int(expr: pl.Expr) -> pl.Expr:
    """Integer with thousands separators, in Persian digits."""
    v = expr.fill_null(0).fill_nan(0).cast(pl.Int64).clip(0)
    parts = [(v // 1_000_000_000), (v // 1_000_000) % 1000, (v // 1000) % 1000, v % 1000]
    pad = lambda p: p.cast(pl.Utf8).str.zfill(3)
    out = (pl.when(v >= 1_000_000_000).then(pl.concat_str([parts[0].cast(pl.Utf8), pad(parts[1]), pad(parts[2]), pad(parts[3])], separator=","))
           .when(v >= 1_000_000).then(pl.concat_str([parts[1].cast(pl.Utf8), pad(parts[2]), pad(parts[3])], separator=","))
           .when(v >= 1000).then(pl.concat_str([parts[2].cast(pl.Utf8), pad(parts[3])], separator=","))
           .otherwise(v.cast(pl.Utf8)))
    return _fa(out)


def _pct(expr: pl.Expr) -> pl.Expr:
    return _fa((expr.fill_nan(None).fill_null(0) * 100).round(0).cast(pl.Int64).cast(pl.Utf8)) + pl.lit("٪")


def _dec(expr: pl.Expr) -> pl.Expr:
    """0..1 with two decimals ("0.07" -> "۰٫۰۷")."""
    v = (expr.fill_nan(None).fill_null(0) * 100).round(0).cast(pl.Int64)
    return _fa(pl.concat_str([(v // 100).cast(pl.Utf8), (v % 100).cast(pl.Utf8).str.zfill(2)], separator="."))


def _verdict(score: pl.Expr, echo: pl.Expr, unit: str) -> pl.Expr:
    return (pl.lit(f" امتیاز مدل برای این {unit} ") + _dec(score) + pl.lit(" از ۱ است (مرز تصمیم ۰٫۵)؛ ")
            + pl.when(echo).then(pl.lit(f"پس این {unit} اتاق پژواک تشخیص داده شد."))
            .otherwise(pl.lit(f"پس نشانه‌ی کافی از اتاق پژواک در این {unit} دیده نشد.")))


def thread_reports(table: pl.DataFrame, t: pl.DataFrame) -> pl.DataFrame:
    """table: the v2 metrics table (cluster, analyzed, ...); t: thread_features (same row
    order). -> (cluster, report) for the analyzed threads."""
    d = pl.concat([table.select("cluster", "analyzed", "node_count", "echo_chamber_score", "is_echo_chamber"),
                   t.select("m", "height", "aar", "disagree_share", "agree_reply_rate", "dissent_reply_rate",
                            "centrality", "camp_dominance")], how="horizontal").filter(pl.col("analyzed"))
    dis_n = (pl.col("disagree_share").fill_nan(None).fill_null(0) * pl.col("m")).round(0)
    agree_n = (pl.col("aar").fill_nan(None).fill_null(0) * pl.col("m")).round(0)
    gap = pl.col("agree_reply_rate") - pl.col("dissent_reply_rate")
    dissent = (pl.when(dis_n == 0).then(pl.lit(" هیچ پاسخ مخالفی در این رشته دیده نشد."))
               .when(agree_n == 0).then(pl.lit(" در این رشته پاسخ موافقی دیده نشد."))
               .otherwise(pl.lit(" از پاسخ‌های مخالف ") + _pct(pl.col("dissent_reply_rate"))
                          + pl.lit(" خودشان پاسخی گرفتند، در برابر ") + _pct(pl.col("agree_reply_rate"))
                          + pl.lit(" برای پاسخ‌های موافق")
                          + pl.when(gap > 0.1).then(pl.lit("؛ یعنی مخالفت کمتر شنیده شد."))
                          .when(gap < -0.1).then(pl.lit("؛ یعنی مخالفت بیشتر به بحث کشیده شد."))
                          .otherwise(pl.lit("؛ یعنی با مخالفت و موافقت تقریباً یکسان برخورد شد."))))
    text = (pl.lit("این رشته ") + _int(pl.col("node_count")) + pl.lit(" پیام دارد: پیام نخست و ") + _int(pl.col("m"))
            + pl.lit(" پاسخ، با عمیق‌ترین زنجیره‌ی ") + _int(pl.col("height")) + pl.lit(" مرحله‌ای. ")
            + _pct(pl.col("centrality")) + pl.lit(" پاسخ‌ها مستقیم به پیام نخست بودند. ")
            + _pct(pl.col("aar")) + pl.lit(" پاسخ‌ها با پیامی که به آن جواب دادند موافق بودند و ")
            + _pct(pl.col("disagree_share")) + pl.lit(" مخالف.") + dissent
            + pl.when(pl.col("node_count") < MIN_ECHO_SIZE)
            .then(pl.lit(" این رشته برای داوری کوچک است (کمتر از ۵ پیام)، پس اتاق پژواک شمرده نمی‌شود."))
            .otherwise(_verdict(pl.col("echo_chamber_score"), pl.col("is_echo_chamber"), "رشته")))
    return d.select("cluster", text.alias("report"))


def group_reports(table: pl.DataFrame, feats: pl.DataFrame, n_members: np.ndarray) -> pl.DataFrame:
    """table: the group metrics table (cluster, analyzed, ...); feats: G_FEATURES (same
    row order). -> (cluster, report) for the analyzed groups."""
    d = pl.concat([table.select("cluster", "analyzed", "node_count", "echo_chamber_score", "is_echo_chamber"),
                   feats.select("explicit_share", "agree_share", "cue_disagree_share", "negated_share",
                                "dis_explicit_reply_rate", "agree_explicit_reply_rate", "silence_after_dis",
                                "dissenter_share", "dissenter_persist", "dis_trend", "top1_share"),
                   pl.DataFrame({"members": n_members})], how="horizontal").filter(pl.col("analyzed"))
    dis = pl.col("cue_disagree_share").fill_nan(None).fill_null(0) + pl.col("negated_share").fill_nan(None).fill_null(0)
    answered = (pl.when(pl.col("dis_explicit_reply_rate").is_null() | pl.col("agree_explicit_reply_rate").is_null()).then(pl.lit(""))
                .otherwise(pl.lit(" پیام‌های مخالف در ") + _pct(pl.col("dis_explicit_reply_rate"))
                           + pl.lit(" موارد ریپلای گرفتند، در برابر ") + _pct(pl.col("agree_explicit_reply_rate"))
                           + pl.lit(" برای پیام‌های موافق.")))
    silence = (pl.when(pl.col("silence_after_dis").is_null()).then(pl.lit(""))
               .when(pl.col("silence_after_dis") > 0.2).then(pl.lit(" پس از مخالفت، گفتگو معمولاً با مکث طولانی‌تری ادامه پیدا کرد."))
               .when(pl.col("silence_after_dis") < -0.2).then(pl.lit(" پس از مخالفت، گفتگو حتی سریع‌تر ادامه پیدا کرد."))
               .otherwise(pl.lit(" پس از مخالفت، گفتگو با همان سرعت همیشگی ادامه پیدا کرد.")))
    dissenters = (pl.col("dissenter_share").fill_nan(None).fill_null(0) * pl.col("members")).round(0)
    persist = (pl.when(dissenters == 0).then(pl.lit(" هیچ عضوی مخالفت نکرد."))
               .otherwise(pl.lit(" از ") + _int(dissenters) + pl.lit(" عضوی که دست‌کم یک بار مخالفت کردند، ")
                          + _pct(pl.col("dissenter_persist")) + pl.lit(" تا یک‌سوم پایانی گروه فعال ماندند.")))
    trend = (pl.when(pl.col("dis_trend").is_null()).then(pl.lit(""))
             .otherwise(pl.lit(" سهم مخالفت از یک‌سوم آغازین تا یک‌سوم پایانی ")
                        + pl.when(pl.col("dis_trend") < -0.03).then(pl.lit("کم شد."))
                        .when(pl.col("dis_trend") > 0.03).then(pl.lit("بیشتر شد."))
                        .otherwise(pl.lit("تقریباً ثابت ماند."))))
    text = (pl.lit("در این گروه ") + _int(pl.col("node_count")) + pl.lit(" پیام از ") + _int(pl.col("members"))
            + pl.lit(" عضو ثبت شد؛ ") + _pct(pl.col("explicit_share"))
            + pl.lit(" پیام‌ها ریپلای بودند و بقیه به پیام قبلیِ دیگران جواب دادند. ")
            + _pct(pl.col("agree_share")) + pl.lit(" پاسخ‌ها موافق بودند و ") + _pct(dis) + pl.lit(" مخالف.")
            + answered + silence + persist + trend
            + pl.lit(" پرکارترین عضو ") + _pct(pl.col("top1_share")) + pl.lit(" پیام‌ها را نوشت.")
            + _verdict(pl.col("echo_chamber_score"), pl.col("is_echo_chamber"), "گروه"))
    return d.select("cluster", text.alias("report"))


class ReportsWriter(_JsonLinesWriter):
    """<anthology>_reports.json: {"<cluster>": "<Persian paragraph>", ...} in cluster order.
    The paragraphs are built from fixed phrases and numbers, so they need no escaping."""
    def __init__(self, path: str):
        super().__init__(path, b"{\n", b"}", b"{}")

    def add_reports(self, df: pl.DataFrame) -> None:
        if df.height:
            self.add(df.select(pl.format('  "{}": "{}"', "cluster", "report").alias("x"))["x"])
