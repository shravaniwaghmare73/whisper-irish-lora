"""LoRA fine-tuning with a plain PyTorch loop.

A hand-written loop rather than the Trainer: it behaves the same across transformers
versions (Colab's changes often), and every choice is visible:

  * LoRA adapters on attention and feed-forward projections of encoder and decoder,
    the base model frozen;
  * augmentation: speed perturbation (0.9x / 1.1x, resampled in numpy) and SpecAugment
    time/frequency masking from Whisper's own config;
  * AdamW, linear warm-up then linear decay, gradient accumulation, fp16 autocast with
    loss scaling on CUDA, gradient clipping;
  * after each epoch the dev WER decides: keep the best adapter, stop after `patience`
    epochs without improvement.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import normaliser
from .metrics import corpus_wer
from .model import add_lora, make_batch, transcribe


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    """Play the clip `factor` times faster by resampling (changes tempo and pitch, as in Kaldi's recipe)."""
    n = max(int(len(x) / factor), 1)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    return peak * max(0.0, (total - step) / max(total - warmup, 1))


def train(
    model,
    processor,
    train_audio: list[np.ndarray],
    train_text: list[str],
    dev_audio: list[np.ndarray],
    dev_text: list[str],
    out_dir: Path,
    epochs: int = 6,
    lr: float = 1e-3,
    batch_size: int = 8,
    grad_accum: int = 2,
    warmup_frac: float = 0.1,
    lora_r: int = 32,
    patience: int = 2,
    speed_p: float = 0.5,
    seed: int = 13,
    generate_kwargs: dict | None = None,
    log=print,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = dev_name == "cuda"

    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model, trainable, total = add_lora(model, r=lora_r, alpha=2 * lora_r)
    model.to(dev_name)
    log(f"LoRA r={lora_r}: {trainable:,} trainable of {total:,} parameters ({100 * trainable / total:.2f}%)")

    tok = processor.tokenizer
    if hasattr(tok, "set_prefix_tokens"):
        tok.set_prefix_tokens(language="english", task="transcribe")
    start_id = model.config.decoder_start_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    steps_per_epoch = math.ceil(len(train_audio) / (batch_size * grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup = int(warmup_frac * total_steps)
    norm = normaliser(processor)

    history = {"train_loss": [], "dev_wer": [], "lr": []}
    best, bad_epochs, step = math.inf, 0, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_audio)))
        random.shuffle(order)
        running, micro = 0.0, 0
        for b in range(0, len(order), batch_size):
            idx = order[b : b + batch_size]
            audio = [speed_perturb(train_audio[i], random.choice((0.9, 1.1))) if random.random() < speed_p else train_audio[i] for i in idx]
            batch = make_batch(audio, processor.feature_extractor, tok, [train_text[i] for i in idx], start_id)
            feats, labels = batch.input_features.to(dev_name), batch.labels.to(dev_name)
            with torch.autocast(dev_name, dtype=torch.float16, enabled=use_amp):
                loss = model(input_features=feats, labels=labels).loss / grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            running += loss.item() * grad_accum
            micro += 1
            if micro % grad_accum == 0 or b + batch_size >= len(order):
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, total_steps, warmup, lr)
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        epoch_loss = running / max(micro, 1)
        hyps = transcribe(model, processor, dev_audio, batch_size=16, generate_kwargs=generate_kwargs)
        dev_wer = corpus_wer([norm(t) for t in dev_text], [norm(h) for h in hyps])["wer"]
        history["train_loss"].append(round(epoch_loss, 4))
        history["dev_wer"].append(dev_wer)
        history["lr"].append(opt.param_groups[0]["lr"])
        log(f"epoch {epoch}/{epochs}  train loss {epoch_loss:.4f}  dev WER {dev_wer:.2%}  ({time.time() - t0:.0f}s)")
        if dev_wer < best - 1e-4:
            best, bad_epochs = dev_wer, 0
            model.save_pretrained(out_dir / "adapter")
            log(f"  saved best adapter (dev WER {dev_wer:.2%})")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"  no dev improvement for {patience} epochs: stopping")
                break
    summary = {
        "epochs_run": len(history["dev_wer"]),
        "best_dev_wer": best,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "trainable_params": trainable,
        "total_params": total,
        "lora_r": lora_r,
        "lr": lr,
        "batch": batch_size * grad_accum,
        "train_utterances": len(train_audio),
        "history": history,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
