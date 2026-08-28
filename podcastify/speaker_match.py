"""Finds segments in an audio file that match an enrolled reference speaker.

Used to auto-filter voice-cloning reference material: given a clip confirmed
clean (just the target speaker), scores rolling windows of a longer, messier
recording and flags which windows are actually that speaker versus
someone/something else (co-host, guest, a donation-alert bot voice, etc).

Uses ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb) rather than the older
resemblyzer/GE2E d-vector model this module started with — on a real
three-speaker recording, resemblyzer gave essentially the same average
similarity to confirmed-solo-speaker windows and confirmed-other-speaker
windows (~0.65 both), i.e. no real discrimination, while ECAPA-TDNN showed a
clear, consistent gap between them. Not a hypothetical upgrade — swapped in
after that head-to-head result.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

TARGET_SAMPLE_RATE = 16000
WINDOW_SECONDS = 2.0

_classifier: EncoderClassifier | None = None


def _get_classifier() -> EncoderClassifier:
    global _classifier
    if _classifier is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        _classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(Path.home() / ".cache" / "speechbrain_ecapa"),
            run_opts={"device": device},
        )
    return _classifier


@dataclass
class ScoredWindow:
    start_sec: float
    end_sec: float
    similarity: float


def _load_mono(path: Path) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != TARGET_SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SAMPLE_RATE)
    return wav.squeeze(0)


def _embed(classifier: EncoderClassifier, wav: torch.Tensor) -> np.ndarray:
    embed = classifier.encode_batch(wav.unsqueeze(0)).squeeze().detach().cpu().numpy()
    return embed / np.linalg.norm(embed)


def enroll_speaker(reference_paths: list[Path]) -> np.ndarray:
    """Averages embeddings from one or more confirmed-clean reference clips."""
    classifier = _get_classifier()
    embeds = [_embed(classifier, _load_mono(p)) for p in reference_paths]
    embed = np.mean(embeds, axis=0)
    return embed / np.linalg.norm(embed)


def score_windows(
    audio_path: Path, target_embedding: np.ndarray, rate: float = 1.0, chunk_seconds: float = 300.0
) -> list[ScoredWindow]:
    """Scores rolling `WINDOW_SECONDS`-long windows against the target embedding.

    Windows that are silence/noise/a different speaker all just score low —
    the caller's threshold handles "not speech" and "wrong speaker" the same
    way, which is what we want here.

    `rate` is windows per second (hop = 1/rate). Scored in `chunk_seconds`
    slices so memory stays bounded regardless of the input's total length —
    same principle as the chunked TTS synthesis.
    """
    classifier = _get_classifier()
    wav = _load_mono(audio_path)
    total_samples = wav.shape[0]
    window_samples = int(WINDOW_SECONDS * TARGET_SAMPLE_RATE)
    hop_samples = int(TARGET_SAMPLE_RATE / rate)
    chunk_samples = int(chunk_seconds * TARGET_SAMPLE_RATE)

    results: list[ScoredWindow] = []
    for chunk_start in range(0, total_samples, chunk_samples):
        chunk = wav[chunk_start : chunk_start + chunk_samples]
        for start in range(0, max(len(chunk) - window_samples, 0) + 1, hop_samples):
            window = chunk[start : start + window_samples]
            if len(window) < window_samples // 2:
                continue
            embed = _embed(classifier, window)
            offset_sec = (chunk_start + start) / TARGET_SAMPLE_RATE
            results.append(
                ScoredWindow(
                    start_sec=offset_sec,
                    end_sec=offset_sec + len(window) / TARGET_SAMPLE_RATE,
                    similarity=float(np.dot(embed, target_embedding)),
                )
            )
    return results


def merge_matching_ranges(
    scores: list[ScoredWindow], threshold: float, merge_gap_sec: float = 1.0, min_duration_sec: float = 2.0
) -> list[tuple[float, float]]:
    """Merges consecutive high-similarity windows into contiguous (start, end) ranges."""
    ranges: list[list[float]] = []
    current: list[float] | None = None
    for s in scores:
        if s.similarity >= threshold:
            if current is None:
                current = [s.start_sec, s.end_sec]
            elif s.start_sec - current[1] <= merge_gap_sec:
                current[1] = s.end_sec
            else:
                ranges.append(current)
                current = [s.start_sec, s.end_sec]
        elif current is not None:
            ranges.append(current)
            current = None
    if current is not None:
        ranges.append(current)
    return [(start, end) for start, end in ranges if end - start >= min_duration_sec]
