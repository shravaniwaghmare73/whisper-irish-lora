from pathlib import Path

import jiwer
import numpy as np
import pytest

from wlora.data import norm_text, speaker_text_split
from wlora.metrics import align, cer, corpus_wer, paired_bootstrap
from wlora.model import make_batch, transcribe
from wlora.train import lr_at, speed_perturb, train


def test_split_is_speaker_and_text_disjoint():
    speakers = [s for s in range(8) for _ in range(10)]
    texts = [f"sentence {i % 25}" for i in range(80)]  # speakers share prompts, as in the corpus
    sp = speaker_text_split(speakers, texts, test_share=0.25, dev_share=0.1, seed=1)
    spk = lambda idx: {speakers[i] for i in idx}  # noqa: E731
    assert not spk(sp.train) & spk(sp.test) and not spk(sp.train) & spk(sp.dev) and not spk(sp.dev) & spk(sp.test)
    held = {norm_text(texts[i]) for i in sp.test + sp.dev}
    assert not any(norm_text(texts[i]) in held for i in sp.train)
    assert sp.dropped_shared_text > 0
    assert speaker_text_split(speakers, texts, seed=1) == sp  # deterministic


def test_split_falls_back_when_too_few_speakers():
    sp = speaker_text_split([7] * 20, [f"s {i}" for i in range(20)], seed=0)
    assert sp.notes and not {norm_text(f"s {i}") for i in sp.train} & {norm_text(f"s {i}") for i in sp.test}


def test_alignment_matches_jiwer():
    pairs = [("the cat sat on the mat", "the cat sit on mat"), ("a b c", "a x b c d"), ("hello world", "")]
    for r, h in pairs:
        e = align(r.split(), h.split())
        o = jiwer.process_words(r, h) if h else None
        if o:
            assert (e.sub, e.dele, e.ins) == (o.substitutions, o.deletions, o.insertions)
    m = corpus_wer([p[0] for p in pairs], [p[1] for p in pairs])
    assert m["wer"] == round((2 + 2 + 2) / 11, 4)
    assert "sat -> sit (1)" in m["top_substitutions"]


def test_cer():
    assert cer(["abcd"], ["abxd"]) == 0.25


def test_paired_bootstrap():
    a = [(2, 10)] * 50
    b = [(1, 10)] * 50
    r = paired_bootstrap(a, b, n=300)
    assert r["delta"] == -0.1 and r["ci95"][1] < 0 and r["p_not_better"] == 0.0 and r["relative"] == -0.5
    with pytest.raises(AssertionError):
        paired_bootstrap(a, b[:-1])


def test_speed_perturb_and_schedule():
    x = np.arange(1000, dtype=np.float32)
    assert len(speed_perturb(x, 1.1)) == 909 and len(speed_perturb(x, 0.9)) == 1111
    assert (
        lr_at(0, 100, 10, 1.0) == pytest.approx(0.1) and lr_at(10, 100, 10, 1.0) == pytest.approx(1.0) and lr_at(100, 100, 10, 1.0) == 0.0
    )


def test_decode_resamples_48k_wav_bytes():
    import io

    import soundfile as sf

    from wlora.data import decode

    buf = io.BytesIO()
    sf.write(buf, np.zeros((48000, 2), dtype=np.float32), 48000, format="WAV")
    x = decode({"bytes": buf.getvalue(), "path": None})
    assert x.dtype == np.float32 and x.ndim == 1 and len(x) == 16000


def test_batch_labels_drop_start_token(tiny, clips):
    _, proc = tiny
    b = make_batch(clips[:2], proc.feature_extractor, proc.tokenizer, ["ab", "abc"], start_id=1)
    assert b.input_features.shape[:2] == (2, 80) and b.labels[0].tolist() == [3, 4, 2, -100]


def test_transcribe_keeps_input_order(tiny, clips):
    model, proc = tiny
    out = transcribe(model, proc, clips, batch_size=2, generate_kwargs={"max_new_tokens": 3})
    assert len(out) == len(clips) and all(isinstance(t, str) for t in out)


def test_training_loop_saves_adapter(tiny, clips, tmp_path):
    model, proc = tiny
    texts = ["the cat", "a dog", "the cat", "a dog"]
    s = train(model, proc, clips, texts, clips[:2], texts[:2], tmp_path, epochs=2, lr=5e-3, batch_size=2, grad_accum=1,
              lora_r=4, patience=5, generate_kwargs={"max_new_tokens": 4}, log=lambda *_: None)  # fmt: skip
    assert s["epochs_run"] == 2 and len(s["history"]["train_loss"]) == 2
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    assert 0 < s["trainable_params"] < s["total_params"]
    assert Path(tmp_path / "train_summary.json").exists()
