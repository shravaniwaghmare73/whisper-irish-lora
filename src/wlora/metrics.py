"""Word error rate with the statistics needed to trust a before/after comparison.

* corpus WER = total edits / total reference words (not a mean of per-utterance WERs,
  which over-weights short clips);
* substitutions, deletions and insertions, from a word-level Levenshtein alignment;
* the most frequent word substitutions, which is where accent effects show up;
* a paired bootstrap over utterances for the WER difference between two systems
  scored on the same clips: a 95% interval and the share of resamples where the
  new system is not better.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass


@dataclass
class Edits:
    sub: int = 0
    dele: int = 0
    ins: int = 0
    ref_words: int = 0
    pairs: list[tuple[str, str]] | None = None

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins


def align(ref: list[str], hyp: list[str]) -> Edits:
    """Levenshtein alignment over words with a backtrace (substitution preferred on ties)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j - 1] + cost, d[i - 1][j] + 1, d[i][j - 1] + 1)
    e = Edits(ref_words=n, pairs=[])
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                e.sub += 1
                e.pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            e.dele += 1
            i -= 1
        else:
            e.ins += 1
            j -= 1
    return e


def corpus_wer(refs: list[str], hyps: list[str]) -> dict:
    tot = Edits(pairs=[])
    per = []
    for r, h in zip(refs, hyps):
        e = align(r.split(), h.split())
        tot.sub, tot.dele, tot.ins, tot.ref_words = tot.sub + e.sub, tot.dele + e.dele, tot.ins + e.ins, tot.ref_words + e.ref_words
        tot.pairs += e.pairs
        per.append((e.errors, e.ref_words))
    w = tot.ref_words or 1
    return {
        "wer": round(tot.errors / w, 4),
        "sub": round(tot.sub / w, 4),
        "del": round(tot.dele / w, 4),
        "ins": round(tot.ins / w, 4),
        "words": tot.ref_words,
        "utterances": len(refs),
        "top_substitutions": [f"{a} -> {b} ({c})" for (a, b), c in Counter(tot.pairs).most_common(12)],
        "_per_utt": per,
    }


def cer(refs: list[str], hyps: list[str]) -> float:
    err = sum(align(list(r), list(h)).errors for r, h in zip(refs, hyps))
    return round(err / max(sum(len(r) for r in refs), 1), 4)


def paired_bootstrap(per_a: list[tuple[int, int]], per_b: list[tuple[int, int]], n: int = 2000, seed: int = 0) -> dict:
    """WER(b) - WER(a) with a 95% interval; p = share of resamples where b is not better than a."""
    assert len(per_a) == len(per_b), "systems must be scored on the same utterances"
    rng = random.Random(seed)
    k = len(per_a)

    def wer(per, idx):
        e = sum(per[i][0] for i in idx)
        w = sum(per[i][1] for i in idx) or 1
        return e / w

    full = list(range(k))
    delta = wer(per_b, full) - wer(per_a, full)
    deltas = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        deltas.append(wer(per_b, idx) - wer(per_a, idx))
    deltas.sort()
    return {
        "delta": round(delta, 4),
        "ci95": [round(deltas[int(0.025 * n)], 4), round(deltas[int(0.975 * n) - 1], 4)],
        "p_not_better": round(sum(x >= 0 for x in deltas) / n, 4),
        "relative": round(delta / max(wer(per_a, full), 1e-9), 4),
    }
