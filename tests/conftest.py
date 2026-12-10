import numpy as np
import pytest
import torch


class CharTokenizer:
    """Tiny stand-in for WhisperTokenizer: one id per character, Whisper-like special ids."""

    pad, start, eos = 0, 1, 2
    alphabet = "abcdefghijklmnopqrstuvwxyz '"

    class _Out:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text):
        return self._Out([self.start] + [3 + self.alphabet.index(c) for c in text.lower() if c in self.alphabet] + [self.eos])

    def batch_decode(self, ids, skip_special_tokens=True):
        out = []
        for row in ids.tolist():
            out.append("".join(self.alphabet[i - 3] for i in row if 3 <= i < 3 + len(self.alphabet)))
        return out

    def normalize(self, text):
        return " ".join(text.lower().split())


class FakeProcessor:
    def __init__(self):
        from transformers import WhisperFeatureExtractor

        self.feature_extractor = WhisperFeatureExtractor(feature_size=80)
        self.tokenizer = CharTokenizer()

    def batch_decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.batch_decode(ids, skip_special_tokens)


@pytest.fixture
def tiny():
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    torch.manual_seed(0)
    cfg = WhisperConfig(
        vocab_size=40, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=1500, max_target_positions=64, num_mel_bins=80,
        decoder_start_token_id=1, pad_token_id=0, eos_token_id=2, bos_token_id=1, suppress_tokens=[], begin_suppress_tokens=[],
    )  # fmt: skip
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config.forced_decoder_ids = None
    return model, FakeProcessor()


@pytest.fixture
def clips():
    rng = np.random.default_rng(0)
    return [rng.standard_normal(16000 * s // 2).astype(np.float32) * 0.1 for s in (2, 3, 2, 4)]
