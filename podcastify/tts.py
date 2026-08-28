import warnings
from pathlib import Path

import torch
from TTS.api import TTS

DEFAULT_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"

# Verified against tts.speakers (see wiki/xtts-builtin-speakers.md) — the preset
# names carry no gender metadata, so pick a known-female one explicitly rather
# than guessing from the string.
DEFAULT_FEMALE_SPEAKER = "Claribel Dervla"


class Synthesizer:
    def __init__(
        self,
        device: str = "auto",
        speaker: str | None = None,
        speaker_wav: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.65,
        repetition_penalty: float = 2.0,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tts = TTS(DEFAULT_MODEL).to(device)
        self.speaker_wav = speaker_wav
        self.speed = speed
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        if speaker_wav:
            self.speaker = None
        else:
            available = self.tts.speakers or []
            self.speaker = speaker or DEFAULT_FEMALE_SPEAKER
            if self.speaker not in available:
                raise RuntimeError(
                    f"Speaker preset {self.speaker!r} not found in this model's {len(available)} presets."
                )

    def _call_kwargs(self, text: str, out_path: Path) -> dict:
        kwargs = {
            "text": text,
            "language": "ru",
            "file_path": str(out_path),
            "speed": self.speed,
            "temperature": self.temperature,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.speaker_wav:
            kwargs["speaker_wav"] = self.speaker_wav
        else:
            kwargs["speaker"] = self.speaker
        return kwargs

    def synth_chunk(self, text: str, out_path: Path) -> None:
        kwargs = self._call_kwargs(text, out_path)
        try:
            self.tts.tts_to_file(**kwargs)
        except torch.cuda.OutOfMemoryError:
            warnings.warn(f"GPU OOM on chunk, retrying on CPU: {text[:60]!r}...")
            torch.cuda.empty_cache()
            self.tts.to("cpu")
            try:
                self.tts.tts_to_file(**kwargs)
            finally:
                self.tts.to(self.device)
