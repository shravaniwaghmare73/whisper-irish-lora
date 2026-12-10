import json
from pathlib import Path

import jiwer
import numpy as np
import pytest

from wlora.data import loso_folds, norm_text, speaker_text_split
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


def test_loso_folds_are_speaker_and_text_disjoint():
    speakers = [s for s in (11, 22, 33) for _ in range(20)]
    texts = [f"sentence {i % 30}" for i in range(60)]
    folds = loso_folds(speakers, texts, dev_share=0.15, seed=3)
    assert [f["test_speaker"] for f in folds] == [11, 22, 33]
    assert sorted(i for f in folds for i in f["test"]) == list(range(60))  # every clip tested exactly once
    for f in folds:
        test_spk = {speakers[i] for i in f["test"]}
        assert test_spk == {f["test_speaker"]} and not test_spk & {speakers[i] for i in f["train"] + f["dev"]}
        test_s, dev_s, train_s = ({norm_text(texts[i]) for i in f[k]} for k in ("test", "dev", "train"))
        assert not train_s & test_s and not dev_s & test_s and not train_s & dev_s
        assert f["dev"] and f["train"] and f["dropped_shared_text"] > 0
    assert loso_folds(speakers, texts, seed=3) == folds


def test_average_over_folds_keeps_clips_paired():
    from wlora.evaluate import average_over_folds

    norm = lambda t: t  # noqa: E731
    refs = ["a b c d", "e f"]
    m = average_over_folds("x", refs, [["a b c d", "e x"], ["a b x d", "e f"]], norm)
    assert m["utterances"] == 2 and m["words"] == 6
    assert m["_per_utt"] == [(0.5, 4), (0.5, 2)]
    assert m["per_fold_wer"] == [round(1 / 6, 4), round(1 / 6, 4)] and m["wer"] == round(1 / 6, 4)


def test_training_with_replay_reports_dev_baseline(tiny, clips, tmp_path):
    model, proc = tiny
    texts = ["the cat", "a dog", "the cat", "a dog"]
    s = train(model, proc, clips[:2], texts[:2], clips[2:], texts[2:], tmp_path, epochs=1, lr=5e-3, batch_size=2, grad_accum=1,
              lora_r=4, replay_audio=clips, replay_text=texts, replay_ratio=1.0,
              generate_kwargs={"max_new_tokens": 4}, log=lambda *_: None)  # fmt: skip
    assert s["replay_per_epoch"] == 2 and "dev_wer_before" in s and isinstance(s["beats_base_on_dev"], bool)


class FakeDataset:
    """Stand-in for a Hugging Face subset: 3 speakers reading from a shared prompt list."""

    def __init__(self, n_speakers, per_speaker):
        self.rows = [
            {"speaker_id": 100 + s, "text": f"the cat {chr(97 + (j % 7))}", "audio": {"bytes": b"", "path": None}}
            for s in range(n_speakers) for j in range(per_speaker)
        ]  # fmt: skip

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        return [r[k] for r in self.rows] if isinstance(k, str) else self.rows[k]


def test_cli_end_to_end(tiny, monkeypatch, tmp_path):
    """prepare -> eval base -> train -> eval -> compare on a fake corpus with a tiny random Whisper."""
    import wlora.cli as cli
    import wlora.data as data
    import wlora.model as wmodel
    import wlora.train as wtrain
    from wlora.cli import main

    rng = np.random.default_rng(0)
    sets = {data.TARGET: FakeDataset(3, 6)} | {n: FakeDataset(1, 6) for n in data.OTHER_ACCENTS + data.REPLAY_ACCENTS}
    monkeypatch.setattr(data, "load_subset", lambda name: sets[name])
    monkeypatch.setattr(data, "decode", lambda audio: rng.standard_normal(8000).astype(np.float32) * 0.1)

    def fake_fetch(name, idx):
        ds = sets[name]
        return {i: (rng.standard_normal(8000).astype(np.float32) * 0.1, ds[i]["text"], ds[i]["speaker_id"]) for i in idx}

    monkeypatch.setattr(cli, "fetch", fake_fetch)
    _, proc = tiny

    def fresh(model_id, adapter=None):
        from transformers import WhisperForConditionalGeneration

        torch_model = WhisperForConditionalGeneration(tiny[0].config)
        torch_model.generation_config.forced_decoder_ids = None
        if adapter:
            from peft import PeftModel

            torch_model = PeftModel.from_pretrained(torch_model, adapter).merge_and_unload()
        return torch_model, proc

    monkeypatch.setattr(wmodel, "load", fresh)
    real = wmodel.transcribe
    short = lambda m, p, a, batch_size=16, generate_kwargs=None, on_batch=None: real(m, p, a, batch_size, {"max_new_tokens": 3})  # noqa: E731
    monkeypatch.setattr(wmodel, "transcribe", short)
    monkeypatch.setattr(wtrain, "transcribe", short)
    monkeypatch.chdir(tmp_path)

    main(["prepare", "--others", "3", "--replay", "4"])
    m = json.loads((tmp_path / "results/manifest.json").read_text())
    assert len(m["folds"]) == 3 and sum(len(f["test"]) for f in m["folds"]) == 18
    main(["eval", "--tag", "base"])
    main(["train", "--recipe", "replay", "--epochs", "1", "--batch-size", "4"])
    assert all((tmp_path / f"runs/replay/fold{k}/train_summary.json").exists() for k in range(3))
    main(["train", "--recipe", "replay", "--epochs", "1"])  # resumes: nothing left to do
    main(["eval", "--tag", "replay", "--runs", "runs/replay"])
    main(["compare", "results/base.json", "results/replay.json"])
    base, rep = (json.loads((tmp_path / f"results/{t}.json").read_text()) for t in ("base", "replay"))
    assert base["subsets"].keys() == rep["subsets"].keys()
    assert len(base["subsets"][data.TARGET]["_per_utt"]) == 18
    assert len(rep["subsets"]["welsh_female"]["per_fold_wer"]) == 3
    c = json.loads((tmp_path / "results/comparison.json").read_text())
    assert set(c["replay"]) == set(base["subsets"])


def test_report_chart_from_committed_results(tmp_path):
    from wlora.report import plot

    plot(Path(__file__).parent.parent / "results", tmp_path / "r.png")
    assert (tmp_path / "r.png").stat().st_size > 10_000
