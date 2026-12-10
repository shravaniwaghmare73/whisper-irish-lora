"""Model loading, LoRA wrapping, batching and transcription."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_id: str, adapter: str | None = None):
    """Whisper model + processor, optionally with a trained LoRA adapter merged in for fast inference."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model, processor


def add_lora(model, r: int = 32, alpha: int = 64, dropout: float = 0.05, targets=LORA_TARGETS):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(targets), bias="none")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, trainable, total


@dataclass
class Batch:
    input_features: torch.Tensor
    labels: torch.Tensor | None = None


def make_batch(
    arrays: list[np.ndarray], feature_extractor, tokenizer=None, texts: list[str] | None = None, start_id: int | None = None
) -> Batch:
    feats = feature_extractor(arrays, sampling_rate=16000, return_tensors="pt").input_features
    if texts is None:
        return Batch(feats)
    ids = [tokenizer(t).input_ids for t in texts]
    width = max(len(x) for x in ids)
    labels = torch.full((len(ids), width), -100, dtype=torch.long)
    for i, x in enumerate(ids):
        labels[i, : len(x)] = torch.tensor(x)
    # The model prepends the decoder start token itself; drop it from the labels if the tokenizer added it
    if start_id is not None and bool((labels[:, 0] == start_id).all()):
        labels = labels[:, 1:]
    return Batch(feats, labels)


@torch.no_grad()
def transcribe(
    model, processor, arrays: list[np.ndarray], batch_size: int = 16, generate_kwargs: dict | None = None, on_batch=None
) -> list[str]:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    kw = {"language": "en", "task": "transcribe", "max_new_tokens": 128} if generate_kwargs is None else generate_kwargs
    model.eval()
    out: list[str] = []
    order = sorted(range(len(arrays)), key=lambda i: len(arrays[i]))  # similar lengths per batch
    texts: dict[int, str] = {}
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        batch = make_batch([arrays[i] for i in idx], processor.feature_extractor)
        ids = model.generate(input_features=batch.input_features.to(dev, dtype), **kw)
        for i, t in zip(idx, processor.batch_decode(ids, skip_special_tokens=True)):
            texts[i] = t.strip()
        if on_batch:
            on_batch(min(b + batch_size, len(order)), len(order))
    out = [texts[i] for i in range(len(arrays))]
    return out
