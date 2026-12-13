# Echo Chamber Detector

Finds echo chambers in group conversations and reply threads — at a hundred million
messages, in under two minutes, on a laptop-class machine.

Reads Telegram Desktop export folders, CSV or Parquet. Outputs per-thread metrics, a
verdict, and a plain-language report.

---

## What counts as an echo chamber

The obvious definition — "everyone agrees" — is wrong. A friendly group where everyone
happens to agree is not an echo chamber: when someone dissents, people argue with them
and they stay. An echo chamber is a group where **dissent is structurally suppressed**:
it gets fewer replies, it fails to propagate down the reply tree, and the people
carrying it drop out.

So agreement alone is never enough. The detector scores a thread on how dissent *behaves*
inside it, not on how much agreement there is.

## How it works

**1. Agreement is read from the text.** Each reply gets a weight in [-1, +1] for how much
it agrees with its parent, extracted from Persian cue phrases rather than a transformer —
a multilingual model costs tens of sentence-pairs per second on CPU, which is weeks for
100M messages.

**2. The graph has no graph object.** Everything is computed from three flat arrays —
source index, destination index, weight — with vectorised Polars/NumPy and a few Numba
kernels. Threads are weakly connected components found by union-find; reply-tree shape,
depth and parent are derived per node. Clusters that are proper trees get fully vectorised
metrics; the rest fall back to an exact BFS.

**3. Metrics.** Standard network measures — E–I index, homophily, entropy, centrality,
diameter — plus three built for this problem:

| Metric | Question it answers |
|---|---|
| `depth_reinforcement` | Does agreement strengthen as you go deeper into the thread? |
| `branch_propagation` | Does dissent spread across branches, or die where it appears? |
| `tree_polarization` | Are the two camps structurally separated in the reply tree? |

These combine into one `echo_chamber_score`, compared against a threshold (default 0.5).

**4. Bounded memory.** For inputs larger than RAM, the chunked pipeline keeps big arrays
in on-disk numpy memmaps and works one slice at a time under a budget (`ECHO_MEMORY_GB`):
bucketed external sort for id numbering, in-place union-find over a disk-backed array, and
stable counting-sort batching. **It produces byte-identical output to the in-memory path**,
which is checked in tests.

## Results

End-to-end, raw files in to final output out, on a 10-core machine with 16 GB RAM:

| Mode | Input | Time | Peak RAM |
|---|---|---|---|
| Reply threads | 100M messages (9.5 GB) | 134 s | 7.7 GB |
| Chat groups | 99.6M messages (37 GB of export folders) | 103 s | 6.2 GB |

Against the engine this replaced: **over 10× faster**, and that engine needed roughly
80 GB of RAM for 200M rows. On 6.5M rows: 43 s / 2.5 GB before, 3.3 s / 1.7 GB after —
with identical output.

**Accuracy**, on the 100M-message run, over 2.93M threads of five or more messages:
79.9% accuracy, 85.1% precision, 77.1% recall.

> **Be careful with that number.** Agreement is read from cue phrases, so accuracy depends
> on how often people use them. Across eight writing styles it ranged 73–84%, and on a
> style where only 37% of messages carried a cue it fell to 64.9%. **A realistic range is
> 65–84% depending on how the group writes.** All figures are on generated data with
> known labels, not on hand-labelled real groups.

## Quick start

```bash
./start.sh          # or: python3 launcher.py
```

The launcher creates a virtualenv, installs `requirements.txt` and serves the UI at
http://127.0.0.1:8780. Point it at `data/sample/` — six labelled groups (three echo
chambers, three not) ship with the repo, with the answers in `labels.csv`.

Generate more:

```bash
python3 service/tools/generate_group_data.py --help
```

Sample message text is generated word salad, not real conversation — it carries the right
token and polarity distribution for the scorer without being readable prose.

The generator is seeded and reproducible, and writes real Telegram-export quirks on
purpose: service messages, photos with no text, text split into entity lists, compact
files with no indentation, and a few groups exported twice with overlapping ranges so
de-duplication gets exercised.

## Assumptions and limitations

- **Agreement is inferred from wording.** Sarcasm, irony and indirect disagreement are
  misread at the message level. The design bets on aggregation: per-thread scores average
  over many messages, so individual errors cancel.
- **Cue-phrase coverage drives accuracy**, as the range above shows.
- **Tuned for Persian.** Another language needs its own cue lists.
- **No labelled real-world ground truth.** Every accuracy figure is against generated data.

## Licence

MIT — see `LICENSE`.
