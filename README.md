# whisper-irish-lora

Fine-tuning OpenAI's Whisper (small, 244M parameters) for **Irish-accented English** with LoRA on a free Colab T4. The evaluation is built to give an honest answer to two questions:
- Does the adapter help on Irish speakers it has never heard?
- What does it cost on other accents?

## Data

The [British Isles English dialects corpus](https://huggingface.co/datasets/ylacombe/english_dialects) from OpenSLR, CC BY-SA 4.0: read sentences recorded at 48 kHz. The corpus is used three ways:

| Role | Subsets | Clips |
|---|---|---|
| Target | `irish_male`: 3 speakers | all 450 |
| Replay during training | `southern_female`, `southern_male` | 150 each |
| Forgetting check | `scottish_female`, `welsh_female`, `northern_female`, `midlands_male` | 100 each |

The Irish subset has only three speakers, so a fixed train/test split would leave one speaker to train on and one to test on. Evaluation is therefore **leave-one-speaker-out**: three folds, each trained on two speakers and tested on the third. Every Irish clip is scored exactly once, by a model that never heard that voice.

The speakers read from a shared prompt list, and the splits close the leaks that creates:
- A training clip is dropped if the held-out speaker reads the same sentence.
- The dev set (15%) is carved out of the training speakers by sentence, so dev sentences never occur in training either.
- Replay and forgetting-check accents are different subsets, so the check never sees a speaker the model trained on.

## Method

Three LoRA recipes are trained on every fold:

| | lr | LoRA rank | Replay |
|---|---|---|---|
| `naive` | 1e-3 | 32 | none |
| `gentle` | 3e-4 | 16 | none |
| `replay` | 3e-4 | 16 | each epoch adds a fresh draw of southern English clips, as many as the Irish ones |

All three share the following:
- Adapters on `q/k/v/out_proj` and `fc1/fc2` of encoder and decoder, with the base weights frozen.
- Speed perturbation (0.9× / 1.1×) and SpecAugment.
- AdamW with 10% warm-up then linear decay, effective batch 16, fp16, gradient clipping.
- Up to 6 epochs with early stopping on dev WER.

The dev WER of the untouched model is measured first. If no epoch beats it, that fold keeps the base model rather than shipping an adapter that made things worse.

The training loop is plain PyTorch rather than the Hugging Face `Trainer`, so it behaves the same on whichever `transformers` version Colab installs. Audio is decoded with soundfile and resampled with a polyphase filter, for the same reason with `datasets`.

**Scoring.**
- References and hypotheses go through Whisper's English text normaliser.
- WER is corpus-level (total edits / total reference words), split into substitutions, deletions and insertions, with the most frequent word substitutions listed.
- For the other accents, every fold model transcribes the same clips and the errors are averaged per clip.
- Every change against the base model is a **paired bootstrap** over clips (2,000 resamples), with a 95% interval and the share of resamples in which the fine-tuned model is not better.

## Results

The run used a Colab T4 with leave-one-speaker-out folds. Every one of the 450 Irish clips (6,058 words) was transcribed by a model that never heard that speaker, and each accent check used 100 clips. All changes are measured against the same untouched `whisper-small`.

![results](docs/results.png)

| Recipe | Irish WER | Change [95% CI] | Scottish | Welsh | Northern | Midlands | LoRA params | Training (3 folds) |
|---|---|---|---|---|---|---|---|---|
| base `whisper-small` | 11.92% | | 5.41% | 5.12% | 5.36% | 5.32% | | |
| `naive` (lr 1e-3, r 32) | 12.12% | +0.20 [−0.94, +1.31] | **6.99%** ↑ | 5.73% | **7.61%** ↑ | **7.37%** ↑ | 13.0 M (5.1%) | 8.9 min |
| `gentle` (lr 3e-4, r 16) | 10.53% | **−1.39 [−2.39, −0.46]** | 5.67% | 5.28% | 6.10% | 5.50% | 6.5 M (2.6%) | 10.2 min |
| `replay` (gentle + replay) | **9.85%** | **−2.06 [−3.07, −1.05]** | 5.18% | **4.19%** ↓ | 4.91% | **4.30%** ↓ | 6.5 M (2.6%) | 17.8 min |

The other-accent columns are the mean over the three fold models. Bold arrows mark changes whose paired-bootstrap probability of not being an improvement (↓) or a degradation (↑) is below 5%.

What the run shows:
- **Naive fine-tuning didn't help, and it caused forgetting.** With a high learning rate and a large adapter, training loss fell to 0.03–0.06 within 3–6 epochs. Yet Irish WER on new speakers didn't move, and three of the four other accents got significantly worse, by 1.6 to 2.2 points.
- **Gentler training transferred.** The lower learning rate and smaller adapter cut Irish WER by 1.4 points (−12% relative), and the interval excludes zero. The other accents stayed within noise.
- **Replay helped Irish further and protected the other accents.** Mixing southern English clips into every epoch gave the largest Irish gain: 2.1 points, −17% relative, a word error rate of 9.85% against 11.92%. None of the other accents got worse, and Welsh and Midlands improved slightly. Replay accents and checked accents are different subsets, so this is not leakage.
- **The gains hold for every speaker, the hardest most of all.** Speaker 4310 is the hardest by far (24.5% WER for the base model). Replay brings them to 20.1%. Speaker 2484 goes from 8.3% to 6.4%, and speaker 3397, already at 3.5%, is unchanged. Naive training made 3397 worse (5.5%).
- **Most of the gain is fewer substitutions.** Substitution errors fell from 9.1% to 7.2% of words. The base model's most common accent confusions mostly disappear: it heard "in" as "and" 13 times and "to" as "the" 12 times; after replay, 2 and 4.

An earlier version of this project split the speakers once: one training speaker, about 8 minutes of audio. It reproduced the naive failure exactly, with no Irish gain and worse Scottish and Northern. That led to the move to leave-one-speaker-out folds and to replay.

**Caveats.** There are three Irish speakers, all male, all reading prompts. The results say how well the model adapts to these voices. They don't show it generalises to Irish English as a whole, or to spontaneous speech.

## Run it

Open `notebooks/train_colab.ipynb` in Colab, choose a **T4 GPU** runtime and run all cells (about 45–60 minutes). Or, on any machine with a GPU:

```bash
pip install -e ".[dev]"
python -m pytest -q          # offline: the whole pipeline end to end on a fake corpus with a tiny random Whisper
wlora prepare                # folds, replay and check clips -> results/manifest.json
wlora eval --tag base
for r in naive gentle replay; do
  wlora train --recipe $r    # one adapter per fold -> runs/$r/fold0..2
  wlora eval --tag $r --runs runs/$r
done
wlora compare results/base.json results/naive.json results/gentle.json results/replay.json
wlora report                 # -> docs/results.png
```

Training and evaluation skip whatever is already on disk, so an interrupted run picks up where it stopped.

## Layout

```
src/wlora/
  data.py       corpus loading, version-independent decoding and resampling, leave-one-speaker-out folds
  model.py      loading (with an adapter merged for inference), LoRA wrapping, batching, length-sorted transcription
  train.py      PyTorch training loop: replay, augmentation, AMP, accumulation, schedule, early stopping on dev WER
  cli.py        prepare / train / eval / compare / report, with resume
  report.py     result charts
  metrics.py    word alignment, corpus WER and S/D/I, CER, top substitutions, paired bootstrap
  evaluate.py   scoring per subset and per speaker, averaging over fold models, comparisons
notebooks/train_colab.ipynb
results/        the run's results: manifest (folds), per-recipe scores, comparisons, training curves per fold
```

Data: Demirsahin, Kjartansson, Gutkin and Rivera, *Open-source Multi-speaker Corpora of the English Accents in the British Isles*, LREC 2020 (OpenSLR 83), CC BY-SA 4.0.
