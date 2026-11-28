"""Coarse age/gender pre-filter for candidate voice-cloning references.

Used only when scouting new voice sources (not part of the `convert` CLI
pipeline) -- lets a search pass reject obviously-mature candidates before
spending listening time on them.

Calibrated against known-age project voices (Khandusha ~35, Nastya ~27,
Lera ~18, YaNastya ~25) plus three confirmed-40+ ToneBooks narrators:
`audeering/wav2vec2-large-robust-24-ft-age-gender` (paper-reported MAE
7.1-10.8 years) compressed every voice under ~35 into a tight 28-34 reading
regardless of true age (Lera at 18 read 32.7 -- a 14.7-year miss, worse than
the paper's own stated MAE) -- it has effectively zero resolution inside the
18-35 range. It DID correctly separate the three confirmed-mature narrators
(39.8/43.6/57.4) from that cluster. So this is only trustworthy as a coarse
"reject clearly mature" gate (see `MATURE_AGE_THRESHOLD`), never as a precise
age reading -- don't report its number as someone's actual estimated age.
"""

import numpy as np
import torch
import torch.nn as nn
import librosa
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

MODEL_NAME = "audeering/wav2vec2-large-robust-24-ft-age-gender"

# Calibrated cutoff, not a precise age boundary (see module docstring): every
# known-young project voice (18-35) read under this; all three confirmed-40+
# narrators read above it.
MATURE_AGE_THRESHOLD = 38.0

_processor = None
_model = None


class _ModelHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features, **kwargs):
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class _AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = _ModelHead(config, 1)
        self.gender = _ModelHead(config, 3)
        self.init_weights()

    def forward(self, input_values):
        hidden_states = self.wav2vec2(input_values)[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits_age = self.age(hidden_states)
        logits_gender = torch.softmax(self.gender(hidden_states), dim=1)
        return hidden_states, logits_age, logits_gender


def _get_model():
    global _processor, _model
    if _model is None:
        _processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
        _model = _AgeGenderModel.from_pretrained(MODEL_NAME)
        _model.eval()
    return _processor, _model


def predict_age_gender(signal: np.ndarray, sr: int) -> tuple[float, dict[str, float]]:
    """Returns (age_years, {'female': p, 'male': p, 'child': p}).

    `age_years` is only meaningful as a coarse signal -- see module docstring.
    """
    processor, model = _get_model()
    if sr != 16000:
        signal = librosa.resample(signal.astype(np.float32), orig_sr=sr, target_sr=16000)
    y = processor(signal, sampling_rate=16000)["input_values"][0].reshape(1, -1)
    y = torch.from_numpy(y)
    with torch.no_grad():
        _, logits_age, logits_gender = model(y)
    age_years = float(logits_age.numpy()[0, 0]) * 100
    female, male, child = logits_gender.numpy()[0]
    return age_years, {"female": float(female), "male": float(male), "child": float(child)}


def looks_mature(signal: np.ndarray, sr: int) -> bool:
    """True if this voice should be screened out as a candidate for "young"
    voice roles -- a coarse reject-only gate, not a precise age estimate."""
    age_years, _ = predict_age_gender(signal, sr)
    return age_years >= MATURE_AGE_THRESHOLD
