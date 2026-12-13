"""
Reading chat groups: Telegram Desktop JSON exports, or flat files from crawlers.

Telegram Desktop export ("Export chat history" -> JSON): one result.json per chat,

    {"name": ..., "type": ..., "id": <chat id>, "messages": [ {"id", "type", "date",
     "date_unixtime", "from", "from_id", "reply_to_message_id", "text", "text_entities",
     ...}, ... ]}

or "Export all data" (one result.json with every chat). A path can be one file, a folder
(searched recursively for *.json) or a .zip of those. The same chat exported several
times (different accounts / crawlers, overlapping periods) is merged: messages are keyed
by (chat id, message id) and duplicates count once.

Flat files -- one CSV, one JSON (a list of message objects, or {"messages": [...]}), NDJSON or
Parquet, one row per message -- take these columns:
    sender_id | from_id | user_id                   who wrote it                  required
    timestamp | date | date_unixtime                when: any common format        required
    text | message                                  the message text               required
    group_id | chat_id | channel_id | peer_id       which chat     (missing: the whole file is one group)
    message_id | id | msg_id                        message id     (missing: the row number; any text)
    reply_to | reply_to_message_id | reply_to_msg_id    replied message (empty, -1, 0 = not a reply)
The time format is detected from the data (time_parser.py, also Jalali and Persian digits);
rows without a readable time or sender are skipped.

The JSON is read in blocks by two compiled passes: one finds where each message object
starts and ends (tracking strings and nesting, so any JSON layout works), the other pulls
out the few fields we need, in parallel over messages, including the text (plain or the
list form with links/bold parts). The text is turned into the keyword-list counts right
away (echo_engine/lexicon.py), so it never has to be kept: each message becomes one small
row of numbers.
"""

from __future__ import annotations

import glob
import json
import os
import re
import tempfile
import zipfile

import numpy as np
import polars as pl
from numba import njit

from echo_engine.lexicon import cue_counts

BLOCK = 64 << 20                        # bytes of JSON read at a time
MAX_DEPTH = 64
NO_REPLY = -1
UNKNOWN_TIME = np.iinfo(np.int64).min

# keys we read inside a message object (code = index)
_KEYS = ["id", "type", "date", "date_unixtime", "from_id", "reply_to_message_id", "text", "from"]
K_ID, K_TYPE, K_DATE, K_UNIX, K_FROM_ID, K_REPLY, K_TEXT, K_FROM = range(len(_KEYS))
_KEY_BYTES = np.frombuffer("".join(_KEYS).encode(), np.uint8).copy()
_KEY_OFF = np.cumsum([0] + [len(k) for k in _KEYS]).astype(np.int64)


# ------------------------------------------------------------------ pass 1: message boundaries
# state slots
S_DEPTH, S_INSTR, S_ESC, S_MSGD, S_EXPKEY, S_KPOS, S_KM, S_KI, S_KIND, S_INNUM, S_NEG, S_NUM, \
    S_LASTID, S_LASTIDD, S_NCHAT, S_MSTART, S_STK = range(17)


def new_state() -> np.ndarray:
    st = np.zeros(S_STK + MAX_DEPTH + 2, np.int64)
    st[S_MSGD] = -1
    st[S_LASTIDD] = -1
    st[S_MSTART] = -1
    return st


@njit(cache=True, nogil=True)
def _scan(buf, n, st, starts, ends, chat_of, chat_ids):
    """Finds complete message objects in buf[:n]. `st` carries the parser state between
    blocks. Returns (number of messages found, offset where the unfinished part starts --
    the caller keeps buf[offset:n] for the next block)."""
    MSG = np.array([109, 101, 115, 115, 97, 103, 101, 115], np.uint8)     # messages
    depth = st[S_DEPTH]; in_str = st[S_INSTR]; esc = st[S_ESC]; msgd = st[S_MSGD]
    expkey = st[S_EXPKEY]; kpos = st[S_KPOS]; km = st[S_KM]; ki = st[S_KI]; kind = st[S_KIND]
    innum = st[S_INNUM]; neg = st[S_NEG]; num = st[S_NUM]
    lastid = st[S_LASTID]; lastidd = st[S_LASTIDD]; nchat = st[S_NCHAT]; mstart = st[S_MSTART]
    found = 0
    i = 0
    while i < n:
        c = buf[i]
        if msgd >= 0 and depth >= msgd:
            # inside the messages array: only strings and nesting matter
            if in_str:
                if esc:
                    esc = 0
                elif c == 92:
                    esc = 1
                elif c == 34:
                    in_str = 0
            elif c == 34:
                in_str = 1
            elif c == 123 or c == 91:
                if depth == msgd and c == 123:
                    mstart = i
                depth += 1
            elif c == 125 or c == 93:
                depth -= 1
                if depth == msgd and c == 125 and mstart >= 0:
                    if found < starts.size:
                        starts[found] = mstart
                        ends[found] = i + 1
                        chat_of[found] = nchat - 1
                        found += 1
                    mstart = -1
                    if found == starts.size:
                        i += 1
                        break
                elif depth < msgd:
                    msgd = -1
            i += 1
            continue
        # outside messages: track keys "messages" and "id"
        if innum:
            if 48 <= c <= 57:
                num = num * 10 + (c - 48)
                i += 1
                continue
            innum = 0
            lastid = -num if neg else num
            lastidd = depth
        if in_str:
            if esc:
                esc = 0
            elif c == 92:
                esc = 1
                km = 0
                ki = 0
            elif c == 34:
                in_str = 0
                if expkey:
                    kind = 1 if (km and kpos == 8) else (2 if (ki and kpos == 2) else 0)
                    expkey = 0
            else:
                if expkey:
                    if kpos >= 8 or c != MSG[kpos]:
                        km = 0
                    if not ((kpos == 0 and c == 105) or (kpos == 1 and c == 100)):
                        ki = 0
                    kpos += 1
            i += 1
            continue
        if c == 34:
            in_str = 1
            if expkey:
                kpos = 0
                km = 1
                ki = 1
        elif c == 123 or c == 91:
            if kind == 1 and c == 91:
                msgd = depth + 1
                chat_ids[nchat] = lastid if lastidd == depth else np.iinfo(np.int64).min
                nchat += 1
                mstart = -1
            depth += 1
            st[S_STK + min(depth, MAX_DEPTH)] = 1 if c == 123 else 2
            expkey = 1 if c == 123 else 0
            kind = 0
        elif c == 125 or c == 93:
            depth -= 1
            kind = 0
        elif c == 44:
            expkey = 1 if st[S_STK + min(depth, MAX_DEPTH)] == 1 else 0
            kind = 0
        elif c == 45 or 48 <= c <= 57:
            if kind == 2:
                innum = 1
                neg = 1 if c == 45 else 0
                num = 0 if c == 45 else c - 48
            kind = 0
        i += 1
    carry = n
    if msgd >= 0 and depth > msgd and mstart >= 0:
        carry = mstart                         # unfinished message: re-read it next time
        depth = msgd
        in_str = 0
        esc = 0
        mstart = -1
    elif found == starts.size:
        carry = i
    st[S_DEPTH] = depth; st[S_INSTR] = in_str; st[S_ESC] = esc; st[S_MSGD] = msgd
    st[S_EXPKEY] = expkey; st[S_KPOS] = kpos; st[S_KM] = km; st[S_KI] = ki; st[S_KIND] = kind
    st[S_INNUM] = innum; st[S_NEG] = neg; st[S_NUM] = num
    st[S_LASTID] = lastid; st[S_LASTIDD] = lastidd; st[S_NCHAT] = nchat; st[S_MSTART] = mstart
    return found, carry


# ------------------------------------------------------------------ pass 2: fields of each message
@njit(cache=True, nogil=True, inline="always")
def _string_end(buf, a, e):
    """a = index after the opening quote -> index of the closing quote."""
    j = a
    while j < e:
        c = buf[j]
        if c == 92:
            j += 2
            continue
        if c == 34:
            return j
        j += 1
    return e


@njit(cache=True, nogil=True)
def _key_code(buf, a, b, kb, ko):
    ln = b - a
    for k in range(ko.size - 1):
        if ko[k + 1] - ko[k] != ln:
            continue
        ok = True
        for t in range(ln):
            if buf[a + t] != kb[ko[k] + t]:
                ok = False
                break
        if ok:
            return k
    return -1


@njit(cache=True, nogil=True, inline="always")
def _hex(c):
    if 48 <= c <= 57:
        return c - 48
    if 97 <= c <= 102:
        return c - 87
    if 65 <= c <= 70:
        return c - 55
    return 0


@njit(cache=True, nogil=True)
def _unescape(buf, a, b, out, o):
    """Copies the JSON string body buf[a:b] to out[o:], decoding escapes; newlines and
    tabs become spaces. Returns the new end of out."""
    j = a
    while j < b:
        c = buf[j]
        if c != 92:
            out[o] = c
            o += 1
            j += 1
            continue
        d = buf[j + 1] if j + 1 < b else 0
        if d == 117 and j + 5 < b:                      # \uXXXX
            cp = (_hex(buf[j + 2]) << 12) | (_hex(buf[j + 3]) << 8) | (_hex(buf[j + 4]) << 4) | _hex(buf[j + 5])
            j += 6
            if 0xD800 <= cp < 0xDC00 and j + 5 < b and buf[j] == 92 and buf[j + 1] == 117:
                lo = (_hex(buf[j + 2]) << 12) | (_hex(buf[j + 3]) << 8) | (_hex(buf[j + 4]) << 4) | _hex(buf[j + 5])
                if 0xDC00 <= lo < 0xE000:
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                    j += 6
            if cp < 0x80:
                out[o] = 32 if cp < 32 else cp
                o += 1
            elif cp < 0x800:
                out[o] = 0xC0 | (cp >> 6); out[o + 1] = 0x80 | (cp & 0x3F)
                o += 2
            elif cp < 0x10000:
                out[o] = 0xE0 | (cp >> 12); out[o + 1] = 0x80 | ((cp >> 6) & 0x3F); out[o + 2] = 0x80 | (cp & 0x3F)
                o += 3
            else:
                out[o] = 0xF0 | (cp >> 18); out[o + 1] = 0x80 | ((cp >> 12) & 0x3F)
                out[o + 2] = 0x80 | ((cp >> 6) & 0x3F); out[o + 3] = 0x80 | (cp & 0x3F)
                o += 4
            continue
        if d == 110 or d == 114 or d == 116 or d == 98 or d == 102:
            out[o] = 32
        else:
            out[o] = d                                  # \" \\ \/
        o += 1
        j += 2
    return o


@njit(cache=True, nogil=True, inline="always")
def _digits(buf, a, b):
    v = 0
    for j in range(a, b):
        c = buf[j]
        if 48 <= c <= 57:
            v = v * 10 + (c - 48)
    return v


@njit(cache=True, nogil=True)
def _iso_seconds(buf, a, b):
    """'YYYY-MM-DDTHH:MM:SS' (local time of the export, taken as UTC) -> unix seconds."""
    if b - a < 19:
        return np.iinfo(np.int64).min
    y = _digits(buf, a, a + 4); m = _digits(buf, a + 5, a + 7); d = _digits(buf, a + 8, a + 10)
    hh = _digits(buf, a + 11, a + 13); mm = _digits(buf, a + 14, a + 16); ss = _digits(buf, a + 17, a + 19)
    y -= 1 if m <= 2 else 0
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    return days * 86400 + hh * 3600 + mm * 60 + ss


@njit(cache=True, nogil=True)
def _sender(buf, a, b):
    """from_id 'user123' -> 123, 'channel123' / 'chat123' -> -123, anything else -> a
    64-bit hash (kept apart from real ids by a high bit)."""
    ln = b - a
    pre = 0
    if ln > 4 and buf[a] == 117 and buf[a + 1] == 115 and buf[a + 2] == 101 and buf[a + 3] == 114:
        pre = 4
    elif ln > 7 and buf[a] == 99 and buf[a + 1] == 104 and buf[a + 2] == 97 and buf[a + 3] == 110:
        pre = 7
    elif ln > 4 and buf[a] == 99 and buf[a + 1] == 104 and buf[a + 2] == 97 and buf[a + 3] == 116:
        pre = 4
    if pre > 0 and ln - pre <= 18:
        ok = True
        for j in range(a + pre, b):
            if not (48 <= buf[j] <= 57):
                ok = False
                break
        if ok:
            v = _digits(buf, a + pre, b)
            return v if pre == 4 and buf[a] == 117 else -v
    h = np.uint64(14695981039346656037)
    for j in range(a, b):
        h = (h ^ np.uint64(buf[j])) * np.uint64(1099511628211)
    return np.int64(h >> np.uint64(2)) | np.int64(1 << 61)


@njit(cache=True, nogil=True)
def _parse_one(buf, s, e, kb, ko, tout):
    """Fields of the message object buf[s:e]; its text goes to tout[s:...] (never longer
    than the raw message). Returns (is_message, id, unix, date_seconds, sender,
    reply_to, text_len, has_sender)."""
    stk = np.zeros(MAX_DEPTH + 2, np.int8)
    d = 0
    expkey = False
    key1 = -1
    key3text = False
    is_msg = False
    mid = np.int64(-1); unix = np.iinfo(np.int64).min; dsec = np.iinfo(np.int64).min
    sender = np.int64(0); has_sender = False; from_name = np.int64(0); has_name = False
    reply = np.int64(-1)
    o = s
    p = s
    while p < e:
        c = buf[p]
        if c == 34:
            q = _string_end(buf, p + 1, e)
            if expkey:
                if d == 1:
                    key1 = _key_code(buf, p + 1, q, kb, ko)
                elif d == 3:
                    key3text = (q - p - 1 == 4 and buf[p + 1] == 116 and buf[p + 2] == 101
                                and buf[p + 3] == 120 and buf[p + 4] == 116)
                expkey = False
            elif d == 1:
                if key1 == 1:                                   # type
                    is_msg = (q - p - 1 == 7 and buf[p + 1] == 109 and buf[p + 2] == 101 and buf[p + 7] == 101)
                elif key1 == 3:                                 # date_unixtime
                    unix = _digits(buf, p + 1, q)
                elif key1 == 2:                                 # date
                    dsec = _iso_seconds(buf, p + 1, q)
                elif key1 == 4:                                 # from_id
                    sender = _sender(buf, p + 1, q)
                    has_sender = True
                elif key1 == 7:                                 # from (name), fallback sender
                    from_name = _sender(buf, p + 1, q)
                    has_name = True
                elif key1 == 6:                                 # text (plain string)
                    o = _unescape(buf, p + 1, q, tout, o)
            elif key1 == 6:
                if d == 2 and stk[2] == 2:                      # text: ["part", {...}, ...]
                    o = _unescape(buf, p + 1, q, tout, o)
                elif d == 3 and stk[2] == 2 and stk[3] == 1 and key3text:
                    o = _unescape(buf, p + 1, q, tout, o)
            p = q + 1
            continue
        if c == 123 or c == 91:
            d += 1
            if d <= MAX_DEPTH:
                stk[d] = 1 if c == 123 else 2
            expkey = c == 123
        elif c == 125 or c == 93:
            d -= 1
        elif c == 44:
            expkey = d <= MAX_DEPTH and stk[d] == 1
        elif c == 45 or 48 <= c <= 57:
            q = p + 1
            while q < e and (48 <= buf[q] <= 57 or buf[q] == 46 or buf[q] == 101 or buf[q] == 69
                             or buf[q] == 43 or buf[q] == 45):
                q += 1
            if d == 1 and (key1 == 0 or key1 == 5) and c != 45:
                v = _digits(buf, p, q)
                if key1 == 0:
                    mid = v
                else:
                    reply = v
            p = q
            continue
        p += 1
    if not has_sender and has_name:
        sender = from_name
        has_sender = True
    return is_msg, mid, unix, dsec, sender, reply, o - s, has_sender


@njit(cache=True, nogil=True)
def _parse_all(buf, starts, ends, m, kb, ko, tout, keep, mid, ts, sender, reply, tlen):
    for i in range(m):
        r = _parse_one(buf, starts[i], ends[i], kb, ko, tout)
        keep[i] = r[0] and r[1] >= 0
        mid[i] = r[1]
        ts[i] = r[2] if r[2] != np.iinfo(np.int64).min else r[3]
        sender[i] = r[4] if r[7] else 0
        reply[i] = r[5]
        tlen[i] = r[6]


@njit(cache=True, nogil=True)
def _compact(tout, starts, idx, tlen, offsets, data):
    for j in range(idx.size):
        i = idx[j]
        a = starts[i]
        o = offsets[j]
        for t in range(tlen[i]):
            data[o + t] = tout[a + t]


def _text_series(tout, starts, idx, tlen) -> pl.Series:
    lens = tlen[idx]
    offsets = np.zeros(idx.size + 1, np.int64)
    np.cumsum(lens, out=offsets[1:])
    data = np.empty(int(offsets[-1]), np.uint8)
    _compact(tout, starts, idx, tlen, offsets, data)
    return pl.Series._from_buffers(pl.String, [pl.Series(data), pl.Series(offsets)])


# ------------------------------------------------------------------ files
def _header_name(path: str) -> str | None:
    """The chat name of a single-chat export (the "name" before "messages")."""
    import json
    with open(path, "rb") as f:
        head = f.read(65536).decode("utf-8", "ignore")
    cut = head.find('"messages"')
    m = re.search(r'"name"\s*:\s*("(?:[^"\\]|\\.)*")', head if cut < 0 else head[:cut])
    try:
        return json.loads(m.group(1)) if m else None
    except ValueError:
        return None


def export_files(path: str, tmp_dir: str | None = None) -> list[str]:
    """Telegram JSON export files under a file / folder / zip path, sorted."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True))
    elif path.lower().endswith(".zip"):
        out = tempfile.mkdtemp(prefix="unzip_", dir=tmp_dir)
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.lower().endswith(".json") and not info.is_dir():
                    target = os.path.realpath(os.path.join(out, info.filename))
                    if target.startswith(os.path.realpath(out) + os.sep):
                        z.extract(info, out)
        files = sorted(glob.glob(os.path.join(out, "**", "*.json"), recursive=True))
    else:
        files = [path]
    return [f for f in files if os.path.getsize(f) > 0]


def is_telegram_export(path: str) -> bool:
    if os.path.isdir(path) or path.lower().endswith(".zip"):
        return True
    if path.lower().endswith(".json"):
        return _json_kind(path) == "telegram"
    return False


def read_export(path: str, on_messages, block: int = BLOCK) -> list[int | None]:
    """Streams one export file: on_messages(raw, starts, ends, chat_of) for every block of
    complete message objects (raw = a private copy of the bytes they span). Returns the
    chat ids in file order (None when an export has no chat id)."""
    st = new_state()
    cap = max(1024, block // 100)
    starts = np.empty(cap, np.int64); ends = np.empty(cap, np.int64); chat_of = np.empty(cap, np.int64)
    chat_ids = np.full(1 << 16, np.iinfo(np.int64).min, np.int64)
    buf = np.empty(block, np.uint8)
    have = 0
    with open(path, "rb") as f:
        eof = False
        while not eof or have:
            if not eof:
                got = f.readinto(memoryview(buf)[have:])
                if not got:
                    eof = True
                have += got or 0
            m, carry = _scan(buf, have, st, starts, ends, chat_of, chat_ids)
            if m:
                a, b = int(starts[0]), int(ends[m - 1])
                on_messages(buf[a:b].copy(), starts[:m] - a, ends[:m] - a, chat_of[:m].copy())
            if carry < have:
                if carry == 0 and m == 0:
                    if eof:
                        break                            # truncated file: unfinished message dropped
                    buf = np.concatenate([buf, np.empty(buf.size, np.uint8)])   # one message > block
                    continue
                buf[:have - carry] = buf[carry:have]
                have -= carry
            else:
                have = 0
            if eof and m == 0:
                break
    nchat = int(st[S_NCHAT])
    return [None if c == np.iinfo(np.int64).min else int(c) for c in chat_ids[:nchat]]


def parse_messages(raw, starts, ends, chat_of) -> pl.DataFrame | None:
    """Message objects -> (chat, id, ts, sender, reply, text); only real messages
    (type "message"), service messages (joins, pins, ...) are dropped."""
    m = starts.size
    tout = np.empty(raw.size, np.uint8)
    keep = np.empty(m, np.bool_); mid = np.empty(m, np.int64); ts = np.empty(m, np.int64)
    sender = np.empty(m, np.int64); reply = np.empty(m, np.int64); tlen = np.empty(m, np.int64)
    _parse_all(raw, starts, ends, m, _KEY_BYTES, _KEY_OFF, tout, keep, mid, ts, sender, reply, tlen)
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return None
    text = _text_series(tout, starts, idx, tlen)
    return pl.DataFrame({"chat": chat_of[idx], "id": mid[idx], "ts": ts[idx],
                         "sender": sender[idx], "reply": reply[idx], "text": text})


# ------------------------------------------------------------------ to normalized parquet parts
MSG_SCHEMA = {"g": pl.Int64, "id": pl.Int64, "ts": pl.Int64, "sender": pl.Int64, "reply": pl.Int64,
              "agree_n": pl.UInt16, "disagree_n": pl.UInt16, "neg_n": pl.UInt16}
CHATS_PER_FILE = 1 << 16


def _reduce_text(frame: pl.DataFrame) -> pl.DataFrame:
    """text -> keyword-list counts (in parallel morsels)."""
    return frame.lazy().with_columns(cue_counts(pl.col("text"))).drop("text").collect(engine="streaming")


def ingest_exports(path: str, out_dir: str, workers: int = 6):
    """All export files -> parquet parts of normalized messages (one part per block) +
    manifest (part, g, rows) + chat table (g, chat_id, name, file, group_id). Files are
    scanned by up to 4 reader threads; blocks are parsed by `workers` threads."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    files = export_files(path, out_dir)
    if not files:
        raise ValueError("no Telegram JSON export (*.json) found at that path")
    parse_pool = ThreadPoolExecutor(max(1, workers))
    slots = threading.Semaphore(max(1, workers) + 2)          # blocks in flight (bounds memory)
    lock = threading.Lock()
    manifest: list[pl.DataFrame] = []
    futures = []
    counter = [0]

    def parse_job(no, raw, starts, ends, chat_of):
        try:
            df = parse_messages(raw, starts, ends, chat_of)
            del raw
            if df is None:
                return
            df = (_reduce_text(df).with_columns((pl.col("chat") + no * CHATS_PER_FILE).alias("g"))
                  .select(list(MSG_SCHEMA)).sort("g", "id"))
            with lock:
                k = counter[0]
                counter[0] += 1
            part = os.path.join(out_dir, f"part_{k:07d}.parquet")
            df.write_parquet(part, compression="lz4", statistics=True)
            rows = df.group_by("g").len().with_columns(pl.lit(part).alias("part"))
            with lock:
                manifest.append(rows)
        finally:
            slots.release()

    def read_file(job):
        no, fp = job

        def submit(raw, starts, ends, chat_of):
            slots.acquire()
            fut = parse_pool.submit(parse_job, no, raw, starts, ends, chat_of)
            with lock:
                futures.append(fut)
        chats = read_export(fp, submit)
        name = _header_name(fp) if len(chats) == 1 else None
        return [(no * CHATS_PER_FILE + i, cid, name, fp) for i, cid in enumerate(chats)]

    chats = []
    with ThreadPoolExecutor(min(4, len(files))) as readers:
        for c in readers.map(read_file, enumerate(files)):
            chats += c
    for fut in futures:
        fut.result()
    parse_pool.shutdown()
    table = pl.DataFrame(chats, schema={"g": pl.Int64, "chat_id": pl.Int64, "name": pl.Utf8, "file": pl.Utf8},
                         orient="row")
    # the group key: the chat id when the export has one, otherwise the file (+ position)
    table = table.with_columns(pl.when(pl.col("chat_id").is_not_null()).then(pl.col("chat_id").cast(pl.Utf8))
                               .otherwise(pl.format("{}#{}", pl.col("file").str.split("/").list.last(),
                                                    pl.col("g") % CHATS_PER_FILE)).alias("group_id"))
    man = pl.concat(manifest) if manifest else pl.DataFrame(schema={"g": pl.Int64, "len": pl.UInt32, "part": pl.Utf8})
    return man, table


# ------------------------------------------------------------------ flat files (CSV / JSON / Parquet / NDJSON)
# One row per message:
#   required  sender_id, timestamp, text
#   optional  group_id   (missing: the whole file is one group, id "1")
#             message_id (missing: the row number; any text works, numbers or not)
#             reply_to   (empty, -1, 0, null = not a reply)
# timestamp: any common format, detected from the data (time_parser.py): unix s/ms/us/ns,
# ISO-8601, US/European dates, 12-hour clocks, Twitter, RFC-2822, Telegram, Excel days, Jalali.
FLAT_ALIASES = {
    "group_id": ["group_id", "chat_id", "channel_id", "peer_id", "group"],
    "id": ["id", "message_id", "msg_id"],
    "sender": ["sender_id", "from_id", "user_id", "author_id", "sender"],
    "date": ["date", "timestamp", "date_unixtime", "time", "created_at"],
    "reply": ["reply_to_message_id", "reply_to", "reply_to_msg_id", "replied_to_id"],
    "text": ["text", "message", "content"],
}
FLAT_REQUIRED = {"sender", "date", "text"}
DEFAULT_GROUP_ID = "1"
_NO_REPLY_TEXT = ["", "-1", "0", "none", "nan", "null"]
_JSON_PEEK = 65536


def _json_kind(path: str) -> str:
    """"telegram" for a Telegram Desktop export, "flat" for one JSON file of message rows
    (a list of objects, or {"messages": [...]} whose rows have no Telegram fields)."""
    with open(path, "rb") as f:
        head = f.read(_JSON_PEEK).decode("utf-8", "ignore").lstrip("\ufeff \t\r\n")
    if head.startswith("["):
        return "flat"
    if re.search(r'"(from_id|date_unixtime|text_entities|chats)"\s*:', head):
        return "telegram"
    return "flat" if '"messages"' in head else "telegram"


def _read_flat_json(path: str) -> pl.DataFrame:
    with open(path, "rb") as f:
        data = json.loads(f.read())
    if isinstance(data, dict):
        data = data.get("messages", [])
    rows = [{k: (None if v is None else str(v)) for k, v in r.items() if not isinstance(v, (dict, list))}
            for r in data if isinstance(r, dict)]
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def _flat_scan(path: str) -> pl.LazyFrame:
    low = path.lower()
    if low.endswith(".parquet"):
        return pl.scan_parquet(path)
    if low.endswith((".ndjson", ".jsonl")):
        return pl.scan_ndjson(path, infer_schema_length=10_000)
    if low.endswith(".json"):
        return _read_flat_json(path).lazy()
    return pl.scan_csv(path, infer_schema=False, quote_char='"')


def flat_columns(path: str) -> dict[str, str] | None:
    """Column mapping when the file is a flat group-chat table, else None."""
    if path.lower().endswith(".json") and _json_kind(path) != "flat":
        return None
    try:
        names = _flat_scan(path).collect_schema().names()
    except Exception:
        return None
    lower = {c.lower(): c for c in names}
    found = {}
    for k, alts in FLAT_ALIASES.items():
        for a in alts:
            if a in lower:
                found[k] = lower[a]
                break
    return found if FLAT_REQUIRED <= set(found) else None


def _seconds(col: pl.Expr) -> pl.Expr:
    """unix seconds / milliseconds or ISO text -> unix seconds."""
    as_num = col.cast(pl.Utf8).str.strip_chars().cast(pl.Float64, strict=False)
    as_dt = (col.cast(pl.Utf8).str.strip_chars().str.replace("Z$", "")
             .str.to_datetime(strict=False, time_unit="ms").dt.epoch("s"))
    return (pl.when(as_num.is_not_null()).then(pl.when(as_num > 1e11).then(as_num / 1000).otherwise(as_num))
            .otherwise(as_dt.cast(pl.Float64))).cast(pl.Int64)


def _sender_expr(col: pl.Expr) -> pl.Expr:
    s = col.cast(pl.Utf8).str.strip_chars()
    num = s.str.extract(r"^(?:user)?(\d{1,18})$").cast(pl.Int64, strict=False)
    neg = s.str.extract(r"^(?:channel|chat|-100|-)(\d{1,18})$").cast(pl.Int64, strict=False)
    hashed = (s.hash(7) // 4).cast(pl.Int64) | (1 << 61)
    return pl.when(num.is_not_null()).then(num).when(neg.is_not_null()).then(-neg).otherwise(hashed)


def _id_expr(col: pl.Expr) -> pl.Expr:
    """A message id (or a reply target) -> Int64: whole numbers keep their value, any other
    text gets a stable number of its own (so message_id and reply_to still match)."""
    s = col.cast(pl.Utf8).str.strip_chars()
    num = s.str.extract(r"^(-?\d{1,18})(?:\.0+)?$").cast(pl.Int64, strict=False)
    hashed = (s.hash(11) // 4).cast(pl.Int64) | (1 << 61)
    return pl.when(s.is_null() | (s == "")).then(None).when(num.is_not_null()).then(num).otherwise(hashed)


def _time_column(lf: pl.LazyFrame, col: str) -> tuple[pl.Expr | pl.Series, list[str]]:
    """Unix seconds of the time column: the fast streaming parser when it reads (almost) every
    value, otherwise the format-detecting parser (time_parser.py) on the whole column."""
    sample = lf.select(pl.col(col).cast(pl.Utf8).str.strip_chars().alias("t")).head(20_000).collect()["t"]
    sample = sample.filter(sample.is_not_null() & (sample != ""))
    if sample.len() == 0:
        return pl.lit(None, pl.Int64), []
    try:
        fast = pl.select(_seconds(pl.lit(sample))).to_series()
        ok = fast.is_not_null() & fast.is_between(631_152_000, 4_102_444_800)
        if ok.mean() >= 0.999:
            return _seconds(pl.col(col)), ["unix / ISO-8601"]
    except pl.exceptions.PolarsError:          # not unix / ISO: detect the format below
        pass
    from echo_engine.time_parser import parse_timestamps
    ts, formats = parse_timestamps(lf.select(pl.col(col)).collect().to_series())
    return ts, formats


def ingest_flat(path: str, cols: dict[str, str], out_dir: str):
    """Flat table -> parquet parts of normalized messages (streaming) + chat table."""
    lf = _flat_scan(path)
    ts, formats = _time_column(lf, cols["date"])
    if isinstance(ts, pl.Series):            # parsed eagerly: attach it to the rows
        lf = lf.collect().with_columns(ts.alias("__ts")).lazy()
        ts = pl.col("__ts")
    g = (pl.col(cols["group_id"]).cast(pl.Utf8).str.strip_chars() if "group_id" in cols
         else pl.lit(DEFAULT_GROUP_ID, pl.Utf8))
    mid = _id_expr(pl.col(cols["id"])) if "id" in cols else pl.int_range(pl.len(), dtype=pl.Int64)
    if "reply" in cols:
        r = pl.col(cols["reply"]).cast(pl.Utf8).str.strip_chars()
        reply = pl.when(r.is_null() | r.str.to_lowercase().is_in(_NO_REPLY_TEXT)).then(pl.lit(NO_REPLY, pl.Int64)) \
            .otherwise(_id_expr(r)).fill_null(NO_REPLY)
    else:
        reply = pl.lit(NO_REPLY, pl.Int64)
    msg = lf.select(g.alias("group_id"), mid.alias("id"), ts.alias("ts"),
                    _sender_expr(pl.col(cols["sender"])).alias("sender"), reply.alias("reply"),
                    *cue_counts(pl.col(cols["text"]).cast(pl.Utf8).fill_null(""))
                    ).filter(pl.col("group_id").is_not_null() & (pl.col("group_id") != "") & pl.col("id").is_not_null()
                             & pl.col("ts").is_not_null() & pl.col("sender").is_not_null())
    raw = os.path.join(out_dir, "flat_raw.parquet")
    msg.sink_parquet(raw, compression="lz4")
    groups = (pl.scan_parquet(raw).select("group_id").unique().collect(engine="streaming").sort("group_id")
              .with_row_index("g").with_columns(pl.col("g").cast(pl.Int64)))
    part = os.path.join(out_dir, "flat.parquet")
    (pl.scan_parquet(raw).join(groups.lazy(), on="group_id").drop("group_id")
     .select(list(MSG_SCHEMA)).sink_parquet(part, compression="lz4", row_group_size=1 << 20))
    os.remove(raw)
    table = groups.with_columns(pl.lit(None, pl.Int64).alias("chat_id"), pl.lit(None, pl.Utf8).alias("name"),
                                pl.lit(path).alias("file"))
    man = pl.scan_parquet(part).group_by("g").len().collect().with_columns(pl.lit(part).alias("part"))
    return man, table.select("g", "chat_id", "name", "file", "group_id")
