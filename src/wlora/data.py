"""Data: Irish English speech for training and testing, other British Isles accents for
replay during training and for a forgetting check.

Source: the OpenSLR British Isles English dialects corpus as published on Hugging Face
(`ylacombe/english_dialects`, CC BY-SA 4.0). Every subset has a single split, so the
splits are made here, and made carefully:

  * speaker-disjoint: the Irish subset has only three speakers, so evaluation is
    leave-one-speaker-out: three folds, each trained on two speakers and tested on the third.
    Every Irish clip is scored once, by a model that never heard that voice;
  * text-disjoint: speakers read from a shared prompt list, so a training clip whose
    (normalised) sentence also occurs in the fold's test set is dropped, and the dev set is
    carved out of the training speakers by sentence, so dev sentences never occur in training;
  * replay and forgetting-check accents are different subsets (southern English for replay;
    Scottish, Welsh, Northern and Midlands for the check), so the check never sees a speaker
    the model was trained on.

Everything is fully determined by the seed, so every model is scored on exactly the same clips.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DATASET = "ylacombe/english_dialects"
TARGET = "irish_male"
OTHER_ACCENTS = ("scottish_female", "welsh_female", "northern_female", "midlands_male")
REPLAY_ACCENTS = ("southern_female", "southern_male")


def norm_text(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split())


@dataclass
class Split:
    train: list[int]
    dev: list[int]
    test: list[int]
    test_speakers: list[int]
    dev_speakers: list[int]
    dropped_shared_text: int
    notes: list[str] = field(default_factory=list)


def speaker_text_split(speakers: list[int], texts: list[str], test_share: float = 0.25, dev_share: float = 0.1, seed: int = 13) -> Split:
    """Speaker-disjoint, text-disjoint train/dev/test split over row indices."""
    rng = random.Random(seed)
    by_spk: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(speakers):
        by_spk[s].append(i)
    spk = sorted(by_spk)
    rng.shuffle(spk)
    n = len(speakers)
    notes = []

    if len(spk) >= 3:
        test_spk, dev_spk, acc = [], [], 0
        for s in spk:  # greedy: add speakers until the test share is reached
            if acc / n < test_share:
                test_spk.append(s)
                acc += len(by_spk[s])
        rest = [s for s in spk if s not in test_spk]
        acc = 0
        for s in rest:
            if acc / n < dev_share and len(rest) - len(dev_spk) > 1:
                dev_spk.append(s)
                acc += len(by_spk[s])
        test = sorted(i for s in test_spk for i in by_spk[s])
        dev = sorted(i for s in dev_spk for i in by_spk[s])
        train = sorted(i for s in spk if s not in test_spk and s not in dev_spk for i in by_spk[s])
    else:
        # Too few speakers for a speaker-disjoint split: fall back to a sentence-disjoint one
        notes.append(f"only {len(spk)} speaker(s): split is sentence-disjoint but not speaker-disjoint")
        test_spk, dev_spk = [], []
        sentences = sorted({norm_text(t) for t in texts})
        rng.shuffle(sentences)
        k_test, k_dev = int(len(sentences) * test_share), int(len(sentences) * dev_share)
        test_s, dev_s = set(sentences[:k_test]), set(sentences[k_test : k_test + k_dev])
        test = [i for i, t in enumerate(texts) if norm_text(t) in test_s]
        dev = [i for i, t in enumerate(texts) if norm_text(t) in dev_s]
        train = [i for i, t in enumerate(texts) if norm_text(t) not in test_s | dev_s]

    held_out = {norm_text(texts[i]) for i in test + dev}
    kept = [i for i in train if norm_text(texts[i]) not in held_out]
    return Split(kept, dev, test, test_spk, dev_spk, len(train) - len(kept), notes)


def loso_folds(speakers: list[int], texts: list[str], dev_share: float = 0.15, seed: int = 13) -> list[dict]:
    """Leave-one-speaker-out folds: test on one speaker, train on the rest minus any clip whose
    sentence the test speaker also reads, with a sentence-disjoint dev slice of the training pool."""
    by_spk: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(speakers):
        by_spk[s].append(i)
    if len(by_spk) < 2:
        sp = speaker_text_split(speakers, texts, test_share=0.25, dev_share=dev_share, seed=seed)
        return [{"test_speaker": None, "train": sp.train, "dev": sp.dev, "test": sp.test,
                 "dropped_shared_text": sp.dropped_shared_text, "notes": sp.notes}]  # fmt: skip
    folds = []
    for k, s in enumerate(sorted(by_spk)):
        rng = random.Random(seed + k)
        test = sorted(by_spk[s])
        test_text = {norm_text(texts[i]) for i in test}
        pool = sorted(i for t, ix in by_spk.items() if t != s for i in ix)
        kept = [i for i in pool if norm_text(texts[i]) not in test_text]
        sentences = sorted({norm_text(texts[i]) for i in kept})
        rng.shuffle(sentences)
        dev_s, n_dev = set(), 0
        count = {x: 0 for x in sentences}
        for i in kept:
            count[norm_text(texts[i])] += 1
        for x in sentences:
            if n_dev >= dev_share * len(kept):
                break
            dev_s.add(x)
            n_dev += count[x]
        folds.append({
            "test_speaker": s,
            "train": [i for i in kept if norm_text(texts[i]) not in dev_s],
            "dev": [i for i in kept if norm_text(texts[i]) in dev_s],
            "test": test,
            "dropped_shared_text": len(pool) - len(kept),
            "notes": [],
        })  # fmt: skip
    return folds


def load_subset(name: str):
    """A Hugging Face subset with audio left undecoded. Decoding happens in `decode`, so the
    code does not depend on which audio backend the installed `datasets` version expects."""
    from datasets import Audio, load_dataset

    ds = load_dataset(DATASET, name, split="train")
    return ds.cast_column("audio", Audio(decode=False))


def decode(audio: dict, target_sr: int = 16000):
    """Raw bytes (or a path) -> mono float32 at 16 kHz, with polyphase resampling (the corpus is 48 kHz)."""
    import io
    from math import gcd

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    src = io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x


def prepare(out: Path, dev_share: float = 0.15, others_per_accent: int = 100, replay_per_accent: int = 150, seed: int = 13) -> dict:
    ds = load_subset(TARGET)
    speakers, texts = [int(x) for x in ds["speaker_id"]], list(ds["text"])
    folds = loso_folds(speakers, texts, dev_share, seed)
    rng = random.Random(seed)
    sample = {}
    for name, k in [(n, others_per_accent) for n in OTHER_ACCENTS] + [(n, replay_per_accent) for n in REPLAY_ACCENTS]:
        n = len(load_subset(name))
        sample[name] = sorted(rng.sample(range(n), min(k, n)))
    seconds = {i: len(decode(ds[i]["audio"])) / 16000 for f in folds for i in f["train"]}
    manifest = {
        "dataset": DATASET,
        "target": TARGET,
        "seed": seed,
        "speakers": {str(s): speakers.count(s) for s in sorted(set(speakers))},
        "folds": folds,
        "others": {n: sample[n] for n in OTHER_ACCENTS},
        "replay": {n: sample[n] for n in REPLAY_ACCENTS},
        "train_hours_per_fold": [round(sum(seconds[i] for i in f["train"]) / 3600, 3) for f in folds],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    return manifest


def irish_eval_order(m: dict) -> list[int]:
    """Every fold's test clips, fold by fold: the order all Irish results are reported in."""
    return [i for f in m["folds"] for i in f["test"]]
