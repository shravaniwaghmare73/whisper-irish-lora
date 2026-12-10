"""Score a model on the Irish test speakers and on the other accents, and compare two runs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .metrics import cer, corpus_wer, paired_bootstrap


def normaliser(processor):
    """Whisper's English normaliser (numbers, spelling variants, punctuation), applied to references and hypotheses alike."""
    tok = getattr(processor, "tokenizer", None)
    if tok is not None and hasattr(tok, "normalize"):
        return tok.normalize
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer({})


def score(name: str, refs: list[str], hyps: list[str], speakers: list[int] | None, norm) -> dict:
    r = [norm(x) for x in refs]
    h = [norm(x) for x in hyps]
    m = corpus_wer(r, h)
    m["cer"] = cer(r, h)
    if speakers is not None:
        by: dict[int, list[int]] = defaultdict(list)
        for i, s in enumerate(speakers):
            by[s].append(i)
        m["per_speaker_wer"] = {str(s): corpus_wer([r[i] for i in ix], [h[i] for i in ix])["wer"] for s, ix in sorted(by.items())}
    m["examples"] = [{"ref": refs[i], "hyp": hyps[i]} for i in range(len(refs)) if r[i] != h[i]][:15]
    m["subset"] = name
    return m


def compare(a: dict, b: dict) -> dict:
    """Paired bootstrap of b against a on every subset both runs scored."""
    out = {}
    for sub in a["subsets"]:
        if sub in b["subsets"]:
            pa, pb = a["subsets"][sub]["_per_utt"], b["subsets"][sub]["_per_utt"]
            out[sub] = {"wer_a": a["subsets"][sub]["wer"], "wer_b": b["subsets"][sub]["wer"], **paired_bootstrap(pa, pb)}
    return out


def save(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
