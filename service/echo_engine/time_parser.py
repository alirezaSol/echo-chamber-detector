"""
Format-detecting time parser for crawled data (used for flat files: CSV / JSON / Parquet).

Crawled message dumps carry time in many shapes: unix seconds / milliseconds /
microseconds / nanoseconds, ISO-8601 with or without a zone, US or European
day/month order, 12-hour clocks, the Twitter API format, RFC-2822 mail dates,
Telegram exports ("06.09.2020 10:15:11 UTC+03:00"), compact 20240101103000,
Excel serial days, and -- for Persian sources -- Jalali (Solar Hijri) dates,
often with Persian digits and month names ("۱۱ دی ۱۴۰۲ ۱۳:۳۰").

`parse_timestamps` never guesses per row. It:
  1. normalizes the text (Persian/Arabic digits -> ASCII, Persian AM/PM and Jalali
     month names, "T" separators, trailing UTC/GMT/Z zone markers);
  2. tries every candidate format on a sample of distinct values and keeps a
     candidate only when its results are plausible dates (1990-2100);
  3. greedily picks the candidates that together cover the sample best (so a
     column mixing two formats still parses), most-covering first -- which also
     settles day/month order from the data itself;
  4. applies only the chosen candidates to the full column, vectorized.

Naive (zone-less) values are taken as UTC, except Jalali dates, which are taken as
Tehran local time (that's what Iranian sources write). Output: unix seconds (Int64),
null where nothing matched.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

PLAUSIBLE_MIN = 631_152_000      # 1990-01-01
PLAUSIBLE_MAX = 4_102_444_800    # 2100-01-01
SAMPLE_SIZE = 5_000
MIN_GAIN = 0.001                 # a candidate must add >= 0.1% of the sample to be kept

_DIGITS = {**{chr(0x06F0 + i): str(i) for i in range(10)},   # Persian ۰-۹
           **{chr(0x0660 + i): str(i) for i in range(10)}}   # Arabic-Indic ٠-٩
_JALALI_MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "امرداد", "مرداد", "شهریور",
                  "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
_JALALI_MONTH_NUM = [1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12]

# strptime formats tried on the normalized text (" " already replaces ISO's "T").
_FORMATS = [
    # ISO / SQL
    "%Y-%m-%d %H:%M:%S%.f%:z", "%Y-%m-%d %H:%M:%S%.f%z", "%Y-%m-%d %H:%M:%S%.f",
    "%Y-%m-%d %H:%M%:z", "%Y-%m-%d %H:%M", "%Y-%m-%d",
    "%Y/%m/%d %H:%M:%S%.f", "%Y/%m/%d %H:%M", "%Y/%m/%d", "%Y.%m.%d %H:%M:%S",
    # month-first (US), 12h and 24h
    "%m/%d/%Y, %I:%M:%S %p", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y, %H:%M:%S",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%m/%d/%y %H:%M",
    # day-first (European / Telegram)
    "%d.%m.%Y %H:%M:%S%.f%:z", "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y",
    "%d/%m/%Y, %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y",
    "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p", "%d/%m/%y %H:%M",
    "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%d-%m-%Y",
    # month names
    "%a %b %d %H:%M:%S %z %Y",                                   # Twitter API
    "%a, %d %b %Y %H:%M:%S%:z", "%a, %d %b %Y %H:%M:%S%z", "%a, %d %b %Y %H:%M:%S",   # RFC 2822
    "%d %b %Y %H:%M:%S%:z", "%d %b %Y %H:%M:%S", "%d %b %Y %H:%M", "%d %B %Y %H:%M", "%d %b %Y", "%d %B %Y",
    "%b %d, %Y %I:%M:%S %p", "%b %d, %Y %I:%M %p", "%B %d, %Y %I:%M %p", "%B %d, %Y at %I:%M %p",
    "%b %d, %Y", "%B %d, %Y", "%b %d %Y %H:%M:%S",
    # compact
    "%Y%m%d%H%M%S", "%Y%m%d",
]

_TIME_TAIL = r"(?:[ ,]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?$"
_JALALI_YMD = r"^(1[34]\d{2})[/\-.](\d{1,2})[/\-.](\d{1,2})" + _TIME_TAIL
_JALALI_DMY = r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](1[34]\d{2})" + _TIME_TAIL


# --- Jalali -> Gregorian ----------------------------------------------------------
def jalali_to_gregorian(jy: int, jm: int, jd: int) -> tuple[int, int, int]:
    """Standard arithmetic Jalali (Solar Hijri) -> Gregorian conversion."""
    jy += 1595
    days = (-355668 + 365 * jy + (jy // 33) * 8 + ((jy % 33) + 3) // 4 + jd
            + ((jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186))
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = (gy % 4 == 0 and gy % 100 != 0) or gy % 400 == 0
    for gm, ml in enumerate([31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 1):
        if gd <= ml:
            return gy, gm, gd
        gd -= ml
    raise ValueError("invalid Jalali date")


_NOWRUZ_FIRST_YEAR = 1300
_NOWRUZ_DAYS: np.ndarray | None = None


def _nowruz_epoch_days() -> np.ndarray:
    """Unix day number of 1 Farvardin for Jalali years 1300..1500 (built once)."""
    global _NOWRUZ_DAYS
    if _NOWRUZ_DAYS is None:
        epoch = date(1970, 1, 1).toordinal()
        _NOWRUZ_DAYS = np.array(
            [date(*jalali_to_gregorian(y, 1, 1)).toordinal() - epoch
             for y in range(_NOWRUZ_FIRST_YEAR, 1501)], dtype=np.int64)
    return _NOWRUZ_DAYS


def _jalali_epoch(text: pl.Series, pattern: str, ymd: bool) -> pl.Series:
    """Vectorized Jalali (Tehran local) -> unix seconds; null where pattern fails."""
    parts = text.str.extract_groups(pattern).struct.unnest()
    y, m, d = (parts["1"], parts["2"], parts["3"]) if ymd else (parts["3"], parts["2"], parts["1"])
    y, m, d = (s.cast(pl.Int64, strict=False).to_numpy() for s in (y, m, d))
    hh, mi, ss = (parts[k].cast(pl.Int64, strict=False).fill_null(0).to_numpy() for k in ("4", "5", "6"))
    ok = ~(np.isnan(y.astype(float)) | np.isnan(m.astype(float)) | np.isnan(d.astype(float)))
    y = np.where(ok, y, _NOWRUZ_FIRST_YEAR).astype(np.int64)
    m = np.where(ok, m, 1).astype(np.int64)
    d = np.where(ok, d, 1).astype(np.int64)
    ok &= (m >= 1) & (m <= 12) & (d >= 1) & (d <= np.where(m <= 6, 31, 30)) & (y <= 1500)
    ok &= (hh < 24) & (mi < 60) & (ss < 60)
    days = _nowruz_epoch_days()[np.clip(y - _NOWRUZ_FIRST_YEAR, 0, 200)] + np.where(
        m <= 6, (m - 1) * 31, 186 + (m - 7) * 30) + (d - 1)
    local = days * 86400 + hh * 3600 + mi * 60 + ss
    out = (
        pl.Series(np.where(ok, local, 0) * 1_000_000, dtype=pl.Int64).cast(pl.Datetime("us"))
        .dt.replace_time_zone("Asia/Tehran", ambiguous="earliest", non_existent="null")
        .dt.epoch("s")
    )
    return out.set(pl.Series(~ok), None) if (~ok).any() else out


# --- text normalization ------------------------------------------------------------
# Each step is applied to the full column only if it changes something in the sample,
# so clean ISO / unix columns skip the regex passes entirely.
_NORMALIZE_STEPS = [
    lambda t: t.str.replace_many(list(_DIGITS), list(_DIGITS.values())),
    lambda t: t.str.replace_many(["ق.ظ", "ب.ظ", "ق ظ", "ب ظ"], ["AM", "PM", "AM", "PM"]),
    lambda t: t.str.replace_many([f" {n} " for n in _JALALI_MONTHS], [f"/{k:02d}/" for k in _JALALI_MONTH_NUM]),
    lambda t: t.str.replace_all("،", ",", literal=True),
    lambda t: t.str.replace(r"(\d)T(\d)", "${1} ${2}"),
    lambda t: t.str.replace(r"\s*(?:UTC|GMT)\s*([+-]\d{1,2}:?\d{2})$", "${1}"),
    lambda t: t.str.replace(r"\s*(?:UTC|GMT|Z)$", "+00:00"),
    lambda t: t.str.replace(r"(\d) ([+-]\d{2}:?\d{2})$", "${1}${2}"),
    lambda t: t.str.replace_all(r"\s+", " "),
]


def _normalize(t: pl.Series, steps: list[int]) -> pl.Series:
    for i in steps:
        t = _NORMALIZE_STEPS[i](t)
    return t


def _needed_steps(sample: pl.Series) -> list[int]:
    steps = []
    for i, step in enumerate(_NORMALIZE_STEPS):
        changed = step(sample)
        if not (changed == sample).fill_null(True).all():
            steps.append(i)
            sample = changed
    return steps


# --- candidates ------------------------------------------------------------------
def _candidates() -> list[tuple[str, callable]]:
    """(name, fn(normalized Utf8 Series) -> Int64 unix-seconds Series)."""
    def epoch(t: pl.Series) -> pl.Series:
        num = t.cast(pl.Float64, strict=False)
        a = num.abs()
        sec = (pl.select(pl.when(a < 1e11).then(num).when(a < 1e14).then(num / 1e3)
                         .when(a < 1e17).then(num / 1e6).otherwise(num / 1e9)).to_series())
        return sec.floor().cast(pl.Int64, strict=False)

    def excel(t: pl.Series) -> pl.Series:
        num = t.cast(pl.Float64, strict=False)
        num = num.set(~((num > 20_000) & (num < 80_000)).fill_null(True), None)
        return ((num - 25569) * 86400).floor().cast(pl.Int64, strict=False)

    def strp(fmt: str):
        aware = "%z" in fmt or "%:z" in fmt
        dtype = pl.Datetime("us", "UTC") if aware else pl.Datetime("us")
        def f(t: pl.Series) -> pl.Series:
            return t.str.strptime(dtype, fmt, strict=False).dt.epoch("s")
        return f

    return ([("unix", epoch)]
            + [(f"strptime {f}", strp(f)) for f in _FORMATS]
            + [("jalali y/m/d", lambda t: _jalali_epoch(t, _JALALI_YMD, True)),
               ("jalali d/m/y", lambda t: _jalali_epoch(t, _JALALI_DMY, False)),
               ("excel serial", excel)])


def _plausible(v: pl.Series) -> np.ndarray:
    return ((v >= PLAUSIBLE_MIN) & (v < PLAUSIBLE_MAX)).fill_null(False).to_numpy()


# --- public API -----------------------------------------------------------------
def parse_timestamps(series: pl.Series) -> tuple[pl.Series, list[str]]:
    """Any time column -> (unix seconds Int64, names of the detected formats)."""
    dt = series.dtype
    if dt == pl.Datetime or isinstance(dt, pl.Datetime):
        s = series if series.dtype.time_zone else series.dt.replace_time_zone("UTC")
        return s.dt.epoch("s"), [f"datetime {dt}"]
    if dt == pl.Date:
        return series.cast(pl.Datetime("us")).dt.epoch("s"), ["date"]
    if dt.is_numeric():
        series = series.cast(pl.Utf8)

    raw = series.cast(pl.Utf8).str.strip_chars()
    nonempty = raw.drop_nulls()
    nonempty = nonempty.filter(nonempty != "")
    if nonempty.len() == 0:
        return pl.Series(series.name, [None] * series.len(), dtype=pl.Int64), []
    pool = nonempty.sample(min(SAMPLE_SIZE * 20, nonempty.len()), seed=0).unique()
    raw_sample = pool.sample(min(SAMPLE_SIZE, pool.len()), seed=0)
    steps = _needed_steps(raw_sample)
    sample = _normalize(raw_sample, steps)
    text = _normalize(raw, steps)

    cands = _candidates()
    hits = []
    for name, fn in cands:
        try:
            hits.append(_plausible(fn(sample)))
        except Exception:      # a format the engine can't use on this data -> skip
            hits.append(np.zeros(sample.len(), dtype=bool))

    chosen: list[int] = []
    covered = np.zeros(sample.len(), dtype=bool)
    while True:
        gains = [(h & ~covered).sum() for h in hits]
        best = int(np.argmax(gains))
        if gains[best] < max(1, MIN_GAIN * sample.len()):
            break
        chosen.append(best)
        covered |= hits[best]

    if not chosen:
        return pl.Series(series.name, [None] * series.len(), dtype=pl.Int64), []
    parsed = [cands[i][1](text) for i in chosen]
    parsed = [p.set(pl.Series(~_plausible(p)), None) for p in parsed]
    out = pl.select(pl.coalesce(parsed)).to_series().cast(pl.Int64).alias(series.name)
    return out, [cands[i][0] for i in chosen]
