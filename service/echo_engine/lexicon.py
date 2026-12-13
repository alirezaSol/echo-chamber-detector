"""
Agreement from Persian text with a keyword list -- the `weight` of each reply, computed
inside the pipeline when the input has a `text` column instead of a `weight` column.

How a reply gets its weight (-1 disagree .. +1 agree):

  1. Normalize: Arabic ي/ك -> Persian ی/ک, diacritics removed, zero-width non-joiner and
     punctuation -> space, so «درست‌ نیست» and «درست نیست» are the same.
  2. Count agree phrases (A) and disagree phrases (D) in the reply. Longer phrases win
     over the shorter phrases inside them: «موافق نیستم» is one disagree phrase, not the
     agree word «موافق» plus something.
  3. A or D found:  weight = (A - D) / (A + D + 0.5)   one agree phrase -> +0.67,
                                                      one disagree phrase -> -0.67
     nothing found: the reply has MORE negation words than its parent -> -0.35 (it
                    probably contradicts it), otherwise +0.15 (weak agreement: replies
                    that just continue the topic).

Step 3's fallback compares the reply with its parent's text; this is the "cue + negation
asymmetry" rule that scored best of the keyword methods on public Persian test sets
(agree-vs-disagree accuracy 0.51 FarsTail / 0.78 Zarharan / 0.54 ParsiNLU; a large
multilingual NLI model reaches 0.74 / 0.83 / 0.86 but is ~3,000x slower).

Everything is a vectorized Polars expression on the text (Aho-Corasick phrase matching +
one regex), so the text is reduced to three small numbers per message (A, D, negations)
while the CSV is being read and never has to sit in memory.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

AGREE = [
    "موافقم", "کاملا موافقم", "موافق هستم", "باهات موافقم", "باهاتون موافقم", "دقیقا", "دقیقا همینه",
    "درسته", "درست میگی", "درست میگید", "درست گفتی", "راست میگی", "راست میگید", "حق با شماست",
    "حق با توئه", "حق داری", "حق دارید", "حرف حساب", "حرف دلمو زدی", "همینطوره", "همین طوره", "همینه",
    "دمت گرم", "دمتون گرم", "آفرین", "احسنت", "صد در صد", "صددرصد", "قطعا", "کاملا درسته", "بله",
    "آره", "اره", "البته", "تایید میکنم", "تایید", "منم همینو میگم", "منم همین فکرو میکنم",
    "عالی گفتی", "خوب گفتی", "خیلی خوب گفتی", "اشتباه نکردی", "اشتباه نمیکنی", "بیراه نمیگی",
    "👍", "👏", "✅", "💯", "❤️",
]
DISAGREE = [
    "موافق نیستم", "مخالفم", "کاملا مخالفم", "قبول ندارم", "قبول نیست", "درست نیست", "اینطور نیست",
    "این طور نیست", "اینطوری نیست", "اشتباه", "اشتباهه", "غلط", "غلطه", "دروغ", "دروغه", "چرت",
    "چرنده", "مزخرف", "شایعه", "تکذیب", "نادرست", "نخیر", "ابدا", "هرگز", "این چه حرفیه",
    "چی میگی", "چی داری میگی", "حرف مفت", "خیالبافی", "توهم", "👎", "❌", "🤦",
]
# negation words: verbs with the negative prefix (نمی‌…, ن + common stems), نیست…, نه, هیچ
NEGATION = (r"\b(نه|نخیر|هیچ|نیست\w*|نمی\w*|ن(?:دار|داشت|کرد|کن|بود|شد|شو|باید|خواه|گفت|دید|"
            r"دان|میتون|تون|ست|زن|یا|رف|خور)\w*)\b")

_NORMALIZE = {"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "آ",
              "ً": "", "ٌ": "", "ٍ": "", "َ": "", "ُ": "", "ِ": "",
              "ّ": "", "ْ": "", "‌": " ", "‏": "", "‎": "", "ـ": "",
              "،": " ", "؛": " ", "؟": " ", "!": " ", ".": " ", ",": " ", "?": " ", ":": " ", "«": " ",
              "»": " ", "\n": " ", "\t": " ", "ً": ""}

# short words that also occur inside other words (اره in داره) must stand alone
_WHOLE_WORD = {"آره", "اره", "بله", "همینه", "غلط", "غلطه", "چرت", "ابدا", "توهم", "تایید", "قطعا", "دروغ"}
_PHRASES = sorted({**{p: "\x01" for p in AGREE}, **{p: "\x02" for p in DISAGREE}}.items(),
                  key=lambda kv: -len(kv[0]))
AGREE_NO_CUE, NEGATED_REPLY = 0.15, -0.35


def _norm_phrase(p: str) -> str:
    for a, b in _NORMALIZE.items():
        p = p.replace(a, b)
    return p


_PAT = [f" {_norm_phrase(p)} " if p in _WHOLE_WORD else _norm_phrase(p).replace(" ", "  ") for p, _ in _PHRASES]
_REP = [m for _, m in _PHRASES]


def normalized(text: pl.Expr) -> pl.Expr:
    t = text.fill_null("").str.replace_many(list(_NORMALIZE), list(_NORMALIZE.values()))
    return pl.lit(" ") + t.str.replace_all(r"\s+", "  ") + pl.lit(" ")     # doubled spaces: adjacent
                                                                            # whole words both match


def cue_counts(text: pl.Expr) -> list[pl.Expr]:
    """-> expressions agree_n, disagree_n, neg_n (UInt16) for a text column."""
    t = normalized(text)
    marked = t.str.replace_many(_PAT, [f" {m} " for m in _REP], leftmost=True)
    return [marked.str.count_matches("\x01", literal=True).cast(pl.UInt16).alias("agree_n"),
            marked.str.count_matches("\x02", literal=True).cast(pl.UInt16).alias("disagree_n"),
            t.str.count_matches(NEGATION).cast(pl.UInt16).alias("neg_n")]


@njit(cache=True)
def edge_weights(agree, disagree, neg, src, dst, node_neg, out):
    """weight of every reply edge (see module docstring); node_neg[v] = negations in
    message v's own text (-1 when its text is not in the data -> counts as 0)."""
    for i in range(src.size):
        a = agree[i]
        d = disagree[i]
        if a + d > 0:
            out[i] = (np.float64(a) - np.float64(d)) / (np.float64(a) + np.float64(d) + 0.5)
        else:
            pn = node_neg[dst[i]]
            if pn < 0:
                pn = 0
            out[i] = NEGATED_REPLY if neg[i] > pn else AGREE_NO_CUE


@njit(cache=True)
def fill_node_neg(src, neg, node_neg):
    """Message -> its negation count, from its first row as a reply (unset = -1)."""
    for i in range(src.size):
        if node_neg[src[i]] < 0:
            node_neg[src[i]] = neg[i]


def score_pairs(parent: pl.Series, reply: pl.Series) -> np.ndarray:
    """Weights for (parent text, reply text) pairs -- for testing the keyword list."""
    df = pl.DataFrame({"p": parent, "r": reply}).select(
        *cue_counts(pl.col("r")), cue_counts(pl.col("p"))[2].alias("pneg"))
    n = df.height
    out = np.empty(n)
    edge_weights(df["agree_n"].to_numpy(), df["disagree_n"].to_numpy(), df["neg_n"].to_numpy().astype(np.int32),
                 np.arange(n), np.arange(n), df["pneg"].to_numpy().astype(np.int32), out)
    return out
