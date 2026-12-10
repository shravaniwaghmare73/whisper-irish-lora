"""Data: Irish English speech for training and testing, other British Isles accents for a forgetting check.

Source: the OpenSLR British Isles English dialects corpus as published on Hugging Face
(`ylacombe/english_dialects`, CC BY-SA 4.0). Every subset has a single split, so the
splits are made here, and made carefully:

  * speaker-disjoint: test speakers never appear in training, so the score measures the
    accent, not memorised voices;
  * text-disjoint: speakers in this corpus read from a shared prompt list, so any training
    utterance whose (normalised) sentence also occurs in the test set is dropped. Otherwise
    the model could score well by memorising sentences.

The split is chosen greedily over speakers to land close to the requested test share and is
fully determined by the seed, so base and fine-tuned models are scored on exactly the same clips.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATASET = "ylacombe/english_dialects"
TARGET = "irish_male"
OTHER_ACCENTS = ("scottish_female", "welsh_female", "northern_female", "midlands_male")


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


def prepare(out: Path, test_share: float = 0.25, dev_share: float = 0.1, others_per_accent: int = 100, seed: int = 13) -> dict:
    ds = load_subset(TARGET)
    split = speaker_text_split(list(ds["speaker_id"]), list(ds["text"]), test_share, dev_share, seed)
    rng = random.Random(seed)
    others = {}
    for name in OTHER_ACCENTS:
        n = len(load_subset(name))
        others[name] = sorted(rng.sample(range(n), min(others_per_accent, n)))
    seconds = sum(len(decode(ds[i]["audio"])) for i in split.train) / 16000
    manifest = {
        "dataset": DATASET,
        "target": TARGET,
        "seed": seed,
        "split": asdict(split),
        "others": others,
        "counts": {"train": len(split.train), "dev": len(split.dev), "test": len(split.test), "speakers": len(set(ds["speaker_id"]))},
        "train_hours": round(seconds / 3600, 3),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    return manifest
