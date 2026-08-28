# podcastify

Turn a text file or PDF into a narrated audio file (mp3), using local, self-hosted
text-to-speech (Coqui XTTS-v2) — no cloud APIs, no per-request cost. Supports
zero-shot voice cloning from a short reference clip, Russian text normalization
(numbers, acronyms), and optional post-synthesis quality checks (stress-mismatch
retry, hallucination trimming, pause-integrity/text-fidelity report).

## Technical requirements

- **Python**: 3.10+
- **OS**: Linux (developed and tested there; `ffmpeg` subprocess calls and paths
  assume a POSIX shell — Windows/macOS may need adjustment)
- **`ffmpeg`**: must be on `PATH` — used for final audio assembly (concat +
  loudness normalization), not a Python dependency
- **GPU**: optional but strongly recommended for real-time-ish synthesis speed.
  XTTS-v2 runs on CPU too (`--device cpu`), just much slower. Developed against a
  4GB-VRAM card (`resource_guard.py`'s defaults — CPU thread cap, VRAM fraction
  limit, `nice` priority — assume a small/shared GPU; raise `--gpu-memory-fraction`
  and drop `--cpu-threads` if you have more headroom).
- **RAM**: 8GB+ recommended. Some optional models (`--verify-chunks`'s Whisper
  pass, `ruaccent`/`natasha` for Russian stress marking) load in addition to the
  TTS model.
- **Disk**: XTTS-v2 weights + tokenizer/vocoder are a few GB, downloaded on first
  run via Hugging Face Hub.

## Install

```bash
pip install -e .
```

This installs `podcastify` as a CLI (`podcastify` on `PATH`) plus all runtime
dependencies from `pyproject.toml`. For test dependencies: `pip install -e ".[dev]"`
(or `pip install pytest` directly).

## Usage

```bash
# Verbatim narration with a built-in XTTS speaker preset
podcastify book.pdf -o book.mp3 --speaker "Claribel Dervla"

# Clone a voice from a short reference clip instead
podcastify article.txt -o article.mp3 --speaker-wav my_reference.wav

# With post-synthesis QC (stress-mismatch retry/DSP fallback, hallucination
# trimming, and a final pause/text-fidelity report to spot-check)
podcastify book.pdf -o book.mp3 --speaker-wav my_reference.wav --verify-chunks --qc-report
```

Run `podcastify --help` for the full option list (sampling parameters, device
selection, resource limits).

### Russian-specific features

Word-stress checking/correction (`--verify-chunks`) and stress marking rely on
`ruaccent` (neural Russian accentuation) and `natasha` (morphological
disambiguation for grammatically-ambiguous homographs) — both are Python
dependencies, no separate setup needed, but they're Russian-specific and only
matter if you're synthesizing Russian text.

## What this is not (yet)

This is a personal/portfolio project, still early. Not included: a
summarization/rewrite pipeline (verbatim narration only), multi-speaker/dialogue
narration, or a hosted/API version — everything runs locally against a text file
you provide. See the test suite (`tests/`) for what's covered by automated checks
(`pytest -m "not integration"` for fast deterministic-logic tests, `pytest -m
integration` for slower tests against the real Whisper/ruaccent models).
