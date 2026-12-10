# whisper-irish-lora

Fine-tuning OpenAI's Whisper (small, 244M parameters) for **Irish-accented English** with LoRA, on a free Colab T4, and measuring the effect properly:
- on speakers the model never heard in training;
- with confidence intervals;
- with a check that the other accents did not get worse.

## Data

The [British Isles English dialects corpus](https://huggingface.co/datasets/ylacombe/english_dialects) from OpenSLR, CC BY-SA 4.0: read sentences recorded at 48 kHz. The Irish subset (`irish_male`) has 450 clips and is the target. Four other subsets are the forgetting check: Scottish female, Welsh female, Northern English female and Midlands male, 100 random clips each.

The corpus ships as one undivided set per accent, and a naive random split would leak in two ways. The split here closes both:
- **Speaker-disjoint.** Test speakers never appear in training, so the score measures the accent rather than memorised voices.
- **Text-disjoint.** Speakers read from a shared prompt list, so any training clip whose sentence also occurs in the dev or test set is removed. Otherwise the model could simply memorise sentences.

## Method

| | |
|---|---|
| Base model | `openai/whisper-small` |
| Adapter | LoRA r = 32, α = 64, dropout 0.05 on `q/k/v/out_proj` and `fc1/fc2` of encoder and decoder; base weights frozen |
| Augmentation | speed perturbation 0.9× / 1.1× (p = 0.5), SpecAugment time and frequency masking (p = 0.05) |
| Optimiser | AdamW, lr 1e-3, 10% linear warm-up then linear decay, batch 16 (8 × 2 accumulation), gradient clipping 1.0, fp16 |
| Selection | dev WER after every epoch; the best adapter is kept, with early stopping (patience 2) |

The training loop is plain PyTorch rather than the Hugging Face `Trainer`, so it behaves the same on whichever `transformers` version Colab installs. Audio is decoded with soundfile and resampled with a polyphase filter, for the same reason with `datasets`.

**Scoring.** References and hypotheses go through Whisper's English text normaliser. WER is corpus-level (total edits / total reference words), split into substitutions, deletions and insertions, with the most frequent word substitutions listed. The before/after difference comes from a **paired bootstrap** over utterances, 2,000 resamples, with a 95% interval and the share of resamples in which the fine-tuned model is not better.

## Results

<!-- results go here after the Colab run -->

## Run it

On Colab, open `notebooks/train_colab.ipynb`, choose a **T4 GPU** runtime, upload the project zip and run the cells. Or, on any machine with a GPU:

```bash
pip install -e ".[dev]"
python -m pytest -q                       # offline: a tiny random Whisper trains, saves and transcribes
wlora prepare                             # splits -> results/manifest.json
wlora eval --tag base
wlora train                               # adapter -> runs/lora/adapter
wlora eval --tag lora --adapter runs/lora/adapter
wlora compare results/base.json results/lora.json
```

## Layout

```
src/wlora/
  data.py       corpus loading, version-independent decoding and resampling, speaker- and text-disjoint split
  model.py      loading (with an adapter merged for inference), LoRA wrapping, batching, length-sorted transcription
  train.py      PyTorch training loop: augmentation, AMP, accumulation, schedule, early stopping on dev WER
  metrics.py    word alignment, corpus WER and S/D/I, CER, top substitutions, paired bootstrap
  evaluate.py   scoring per subset and per speaker; comparison of two runs
notebooks/train_colab.ipynb
```

Data: Demirsahin, Kjartansson, Gutkin and Rivera, *Open-source Multi-speaker Corpora of the English Accents in the British Isles*, LREC 2020 (OpenSLR 83), CC BY-SA 4.0.
