"""Post-synthesis quality checks.

XTTS-v2 occasionally hallucinates an extra word or two after the end of the
intended text (a known autoregressive-TTS failure mode: the model doesn't
predict the stop token cleanly). This compares the synthesized audio's own
transcription against the text we asked for, and trims off anything trailing
that isn't part of the input.
"""

import difflib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

_model: WhisperModel | None = None
_vad_model = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel("medium", device="cpu", compute_type="int8")
    return _model


def _normalize_word(word: str) -> str:
    # Whisper's Russian output almost never uses "ё" (transcribes it as "е"),
    # so without folding them together an input word like "тёплая" never
    # matches its own transcription "теплая" — the alignment then thinks the
    # real last word is missing/hallucinated-away and can trim into it.
    return re.sub(r"[^\wа-яё]", "", word.lower()).replace("ё", "е")


def trim_hallucinated_tail(wav_path: Path, expected_text: str, buffer_sec: float = 0.15) -> bool:
    """Trims trailing audio the model generated past the end of the intended text.

    Returns True if a trim was applied. Errs toward doing nothing when the
    transcription doesn't confidently align with the expected text — cutting
    real speech by mistake is worse than leaving an occasional hallucinated
    tail in place.
    """
    model = _get_model()
    segments, _ = model.transcribe(str(wav_path), language="ru", word_timestamps=True)
    words = [w for seg in segments for w in seg.words]
    if not words:
        return False

    expected_words = [_normalize_word(w) for w in expected_text.split()]
    expected_words = [w for w in expected_words if w]
    transcribed_norm = [_normalize_word(w.word) for w in words]
    if not expected_words:
        return False

    matcher = difflib.SequenceMatcher(a=expected_words, b=transcribed_norm, autojunk=False)
    last_expected_idx = len(expected_words) - 1
    best_a_end = None
    cutoff_transcribed_idx = None
    for block in matcher.get_matching_blocks():
        if block.size == 0:
            continue
        a_end = block.a + block.size - 1
        if a_end >= last_expected_idx - 1:  # allow 1-word slack for ASR misrecognition
            best_a_end = a_end
            cutoff_transcribed_idx = block.b + block.size - 1

    if cutoff_transcribed_idx is None or cutoff_transcribed_idx >= len(words) - 1:
        return False  # nothing trailing, or couldn't confidently align — leave audio untouched

    # The 1-word-slack case (only the very last expected word failed to align)
    # is meant to tolerate ASR noise on that one word without cutting it. But
    # if there's exactly one leftover transcribed word after the match, that
    # leftover almost certainly *is* the real last word, just misheard by
    # Whisper on this pass -- not a hallucinated addition. Confirmed on a real
    # case: XTTS correctly synthesized "...предотвращает злоупотребления",
    # Whisper transcribed the tail as "...предотвращает зло"/"злобу", and this
    # function used to cut the correctly-spoken word down to a 0.1-0.3s
    # fragment. Only trim here if there's more than one leftover word, which
    # is no longer explainable as a single mis-transcribed word.
    trailing_word_count = len(words) - 1 - cutoff_transcribed_idx
    if best_a_end == last_expected_idx - 1 and trailing_word_count <= 1:
        return False

    cutoff_time = words[cutoff_transcribed_idx].end + buffer_sec
    total_duration = words[-1].end
    if total_duration - cutoff_time < 0.2:
        return False  # negligible tail, not worth trimming

    fade_d = min(0.08, cutoff_time / 2)
    trimmed_path = wav_path.with_suffix(".trimmed.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(wav_path), "-t", f"{cutoff_time:.3f}",
            "-af", f"afade=t=out:st={cutoff_time - fade_d:.3f}:d={fade_d:.3f}",
            "-acodec", "pcm_s16le", str(trimmed_path),
        ],
        check=True,
        capture_output=True,
    )
    trimmed_path.replace(wav_path)
    return True


def trim_internal_pauses(
    wav_path: Path,
    expected_text: str,
    tight_max_ms: int = 150,
    punct_max_ms: int = 450,
) -> bool:
    """Shrinks unnaturally long internal gaps between words down to a natural
    length — but punctuation-aware: a gap right after a comma (a real
    enumeration/clause boundary, e.g. "опавшую листву, [pause] дети спешили")
    gets a generous allowance, while a gap with no textual justification at
    all (e.g. "травяной [pause] чай", "длинный [pause] и суетливый" — XTTS
    sometimes inserts these with nothing in the text to explain them) gets
    trimmed hard.

    An earlier version used one global threshold via ffmpeg's
    `silenceremove`, which can't see *where* in the text a gap falls — tight
    enough to fix the mid-phrase cases, it also ate real enumeration pauses;
    loose enough to keep those, it left the mid-phrase ones too long. Word
    timestamps (from the same transcription step as `trim_hallucinated_tail`)
    let each gap get judged against the actual word before it.

    Returns True if any trim was applied.
    """
    model = _get_model()
    segments, _ = model.transcribe(str(wav_path), language="ru", word_timestamps=True)
    words = [w for seg in segments for w in seg.words]
    if len(words) < 2:
        return False

    orig_tokens = expected_text.split()
    comma_after = [tok.rstrip('.!?"»').endswith(",") for tok in orig_tokens]

    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    edits = []
    for i in range(len(words) - 1):
        gap_start_sec, gap_end_sec = words[i].end, words[i + 1].start
        gap_ms = (gap_end_sec - gap_start_sec) * 1000
        allowed_ms = punct_max_ms if (i < len(comma_after) and comma_after[i]) else tight_max_ms
        if gap_ms > allowed_ms:
            edits.append((int(gap_start_sec * sr), int(gap_end_sec * sr), int(allowed_ms / 1000 * sr)))

    if not edits:
        return False

    for start_sample, end_sample, target_len in sorted(edits, reverse=True):
        if target_len >= end_sample - start_sample:
            continue
        gap_audio = audio[start_sample:end_sample]
        half = target_len // 2
        kept = np.concatenate([gap_audio[:half], gap_audio[len(gap_audio) - (target_len - half) :]])
        audio = np.concatenate([audio[:start_sample], kept, audio[end_sample:]])

    sf.write(str(wav_path), audio, sr)
    return True


# --- Whole-file QC scan (post-assembly) --------------------------------------
#
# Per-chunk checks above (trim_hallucinated_tail, trim_internal_pauses) run on
# each chunk's raw wav *before* concatenation/loudnorm/mp3 encoding, and
# trim_hallucinated_tail's "1-word slack" tolerance (see its docstring)
# deliberately lets a single trailing word through uncorrected to avoid
# re-introducing the "предотвращает злоупотребления" false-positive it was
# built to fix -- which means a single-word hallucination CAN survive
# per-chunk QC (confirmed: "обратно панте." in a real production render,
# 2026-08-19, where "панте" isn't in the source text at all). This section
# re-checks the *final assembled* file as a second pass, which also covers
# anything introduced or exposed by mastering itself (loudnorm, mp3 encoding)
# that per-chunk QC on raw wavs can't see.
#
# Built in response to a listening-feedback session that surfaced a long list
# of scattered issues (breath noise, garbled words, dead-silence gaps,
# mispronunciations) across one rendered file -- the user's own framing was
# that walking through that list by ear, one at a time, doesn't scale and
# should be caught programmatically before a human has to listen at all. This
# is a first pass at that, not a claim of complete coverage.


@dataclass
class QCIssue:
    kind: str
    start: float | None
    end: float | None
    detail: str


def _get_vad_model():
    global _vad_model
    if _vad_model is None:
        from silero_vad import load_silero_vad

        _vad_model = load_silero_vad()
    return _vad_model


def _vad_speech_segments(audio_path: Path) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps, read_audio

    model = _get_vad_model()
    wav = read_audio(str(audio_path), sampling_rate=16000)
    timestamps = get_speech_timestamps(wav, model, sampling_rate=16000, return_seconds=True, min_silence_duration_ms=200)
    return [(t["start"], t["end"]) for t in timestamps]


def check_pause_integrity(
    audio_path: Path,
    expected_pauses_ms: list[int],
    compression_tolerance_ms: float = 200,
    outlier_mad_multiplier: float = 4.0,
    short_blip_sec: float = 0.4,
) -> list[QCIssue]:
    """Compares Silero VAD's speech/silence segmentation of the final audio
    against the pauses `assemble.concat_and_master` was actually told to
    insert between chunks (`expected_pauses_ms`, in chunk order, length ==
    number of chunks). Using a real speech classifier rather than an energy
    threshold matters here: designed room-tone pauses sit at a deliberately
    low but non-zero level (see `assemble.ROOM_TONE_AMPLITUDE`), so a naive
    amplitude cutoff can't tell "intentional quiet pause" from "unexpected
    silence gap" -- it flags both or neither. VAD classifies speech-vs-silence
    directly and, validated against a real 30-chunk render, found exactly 30
    speech segments matching the 30 synthesized chunks.

    The VAD-measured gap is consistently LONGER than the declared
    `pause_after_ms` alone by a wide, file-dependent margin (confirmed on a
    real 30-chunk render: every single gap ran 350-1550ms longer than
    declared) -- XTTS chunks routinely carry their own quiet leading/trailing
    edge (breath, decay) beyond the literal spoken content, which VAD
    correctly excludes from "speech" and this function's naive comparison
    would otherwise misread as a QC problem on nearly every gap. So this
    checks two asymmetric things instead of a single symmetric tolerance:
    - **too short** (`actual < expected - compression_tolerance_ms`): a
      declared pause partially or fully disappeared -- since the natural edge
      bias only ever *adds* time, a gap shorter than declared is never just
      that bias, it's a real compression/merge risk (e.g.
      `trim_internal_pauses` over-shrinking, or two chunks' audio reading as
      one continuous segment).
    - **too long relative to this file's own norm**: outlier detection via
      median + `outlier_mad_multiplier` * MAD over this file's own
      (actual - expected) deltas, not a fixed absolute tolerance -- each
      render's baseline edge-quietness differs (by voice, chunk length,
      DSP-fallback usage), so a fixed cutoff either floods on a normal file
      or misses a real one.

    A segment-count mismatch means a pause vanished (two chunks' audio read
    as one continuous segment) or an unexpected silence appeared *inside* a
    chunk (splitting one chunk's speech into two segments). Either way the
    per-gap comparison that follows may be offset by one from that point on
    -- reported, not silently ignored.
    """
    segments = _vad_speech_segments(audio_path)
    issues: list[QCIssue] = []
    expected_n = len(expected_pauses_ms)
    if len(segments) != expected_n:
        issues.append(
            QCIssue(
                kind="segment_count_mismatch",
                start=None,
                end=None,
                detail=(
                    f"expected {expected_n} spoken chunks, VAD found {len(segments)} speech segments -- "
                    "a pause likely merged two chunks or an unexpected silence split one chunk in two; "
                    "per-gap timings below may be misaligned past this point"
                ),
            )
        )
        if len(segments) > expected_n:
            # Extra segments beyond what was synthesized are almost always an
            # unintended split *inside* a chunk (a noise burst or brief
            # glitch registering as silence), not a genuine designed pause --
            # the smallest real chunk-boundary pause this pipeline ever
            # inserts is SENTENCE_PAUSE_MS (550ms, see normalize.py), before
            # mastering's own edge-quietness bias even adds to that, so a gap
            # well under that floor isn't explainable as a real boundary.
            # Surfaced directly with a timestamp rather than left implicit in
            # the single count-mismatch line above -- this is the mechanical
            # signature of the "choppy syllables" / noise-break symptom
            # reported by ear, which the per-expected-index loop below can no
            # longer localize once the counts disagree.
            unexplained_split_ceiling_ms = 200
            for i in range(len(segments) - 1):
                gap_ms = (segments[i + 1][0] - segments[i][1]) * 1000
                if gap_ms < unexplained_split_ceiling_ms:
                    issues.append(
                        QCIssue(
                            kind="unexpected_internal_split",
                            start=segments[i][1],
                            end=segments[i + 1][0],
                            detail=(
                                f"a {gap_ms:.0f}ms gap split what looks like continuous speech -- "
                                "too short to be a designed pause, likely a noise/glitch break"
                            ),
                        )
                    )

    n_gaps = min(len(segments), expected_n) - 1
    deltas = [
        (segments[i + 1][0] - segments[i][1]) * 1000 - expected_pauses_ms[i] for i in range(n_gaps)
    ]
    if deltas:
        median_delta = float(np.median(deltas))
        mad = float(np.median([abs(d - median_delta) for d in deltas])) or 50.0  # floor to avoid over-sensitivity
        outlier_ceiling = median_delta + outlier_mad_multiplier * mad

        for i in range(n_gaps):
            actual_gap_ms = (segments[i + 1][0] - segments[i][1]) * 1000
            expected_ms = expected_pauses_ms[i]
            delta = deltas[i]
            if actual_gap_ms < expected_ms - compression_tolerance_ms:
                issues.append(
                    QCIssue(
                        kind="pause_compressed",
                        start=segments[i][1],
                        end=segments[i + 1][0],
                        detail=f"gap after chunk {i + 1} is only {actual_gap_ms:.0f}ms, expected ~{expected_ms}ms -- may have merged into adjacent speech",
                    )
                )
            elif delta > outlier_ceiling:
                issues.append(
                    QCIssue(
                        kind="pause_duration_outlier",
                        start=segments[i][1],
                        end=segments[i + 1][0],
                        detail=(
                            f"gap after chunk {i + 1} is {actual_gap_ms:.0f}ms (expected ~{expected_ms}ms) -- "
                            f"unusually long even relative to this file's own typical +{median_delta:.0f}ms edge padding"
                        ),
                    )
                )

    for start, end in segments:
        if end - start < short_blip_sec:
            issues.append(
                QCIssue(
                    kind="short_speech_blip",
                    start=start,
                    end=end,
                    detail=f"speech segment only {(end - start) * 1000:.0f}ms long -- check it's a real word, not breath/mic noise",
                )
            )
    return issues


def check_text_fidelity(audio_path: Path, expected_text: str, min_confidence: float = 0.5) -> list[QCIssue]:
    """Whole-document version of `trim_hallucinated_tail`'s per-chunk check:
    diffs the full transcript of the *final assembled* file against the full
    expected text, catching insertions/deletions the per-chunk 1-word-slack
    tolerance can let through (see this module's top-of-section docstring),
    plus flags low-ASR-confidence words as spot-check candidates.

    The confidence flags are a heuristic, not a verdict -- per
    [[project_tts_eval_metrics_unreliable]] no automated proxy tried on this
    project's audio has tracked real quality reliably on its own. Treat every
    flag here as "worth listening to," not "confirmed broken."
    """
    model = _get_model()
    segments, _ = model.transcribe(str(audio_path), language="ru", word_timestamps=True)
    words = [w for seg in segments for w in seg.words]

    expected_words_raw = expected_text.split()
    expected_words = [_normalize_word(w) for w in expected_words_raw]
    expected_words = [w for w in expected_words if w]
    transcribed_norm = [_normalize_word(w.word) for w in words]

    issues: list[QCIssue] = []
    matcher = difflib.SequenceMatcher(a=expected_words, b=transcribed_norm, autojunk=False)
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "insert" and b2 > b1:
            heard = " ".join(words[i].word.strip() for i in range(b1, b2))
            issues.append(
                QCIssue(
                    kind="possible_hallucination",
                    start=words[b1].start,
                    end=words[b2 - 1].end,
                    detail=f"heard {heard!r}, not present in the expected text near this point",
                )
            )
        elif tag == "delete" and a2 > a1:
            missing = " ".join(expected_words_raw[a1:a2])
            approx_t = words[b1].start if b1 < len(words) else (words[-1].end if words else None)
            issues.append(
                QCIssue(
                    kind="possible_missing_word",
                    start=approx_t,
                    end=approx_t,
                    detail=f"expected {missing!r} around here but it wasn't transcribed (could be a real drop, or just an ASR miss)",
                )
            )
        elif tag == "replace" and a2 > a1 and b2 > b1:
            # A same-slot substitution (word count on both sides may even
            # differ) -- distinct from insert/delete above. Previously
            # dropped entirely: confirmed on a real render that XTTS's own
            # mangled "Тиффани" got transcribed as "Тефани", which this
            # opcode type catches (insert/delete alone never saw it, since
            # nothing was added or removed -- one word became a different
            # one). Reported separately from possible_hallucination because
            # the likely cause is different: garbled pronunciation of a real
            # word, not an extra invented one.
            expected_piece = " ".join(expected_words_raw[a1:a2])
            heard_piece = " ".join(words[i].word.strip() for i in range(b1, b2))
            issues.append(
                QCIssue(
                    kind="possible_garbled_word",
                    start=words[b1].start,
                    end=words[b2 - 1].end,
                    detail=f"expected {expected_piece!r} but heard {heard_piece!r} -- likely mispronounced/garbled, not a clean insertion or omission",
                )
            )

    for w in words:
        if w.probability < min_confidence:
            issues.append(
                QCIssue(
                    kind="low_confidence_word",
                    start=w.start,
                    end=w.end,
                    detail=f"ASR unsure about {w.word.strip()!r} (p={w.probability:.2f}) -- spot check by ear",
                )
            )
    return issues


def check_word_pacing_anomalies(audio_path: Path, mad_multiplier: float = 3.5) -> list[QCIssue]:
    """Flags individual words whose speaking rate (seconds per character) is a
    robust outlier relative to every other word in the same file -- targets the
    "stretched word" artifact documented as an unsolved, recurring problem across
    several voices/adapters (`wiki/tech-debt.md`), not general "naturalness".

    Tested 2026-08-31 against 10 real, already-listened-to project samples with
    known user verdicts (5 explicitly judged good, 5 explicitly judged bad): flagged
    a stretched-word outlier in 3/5 bad clips and 1/5 good clips. It specifically
    caught the cases where the user named a *particular word* as robotic/unclear
    (e.g. "скрывая"/"разговаривая"/"вечер" in `rich_stressmark_round3_mv2.mp3`) --
    but missed bad verdicts driven by overall voice/timbre quality rather than one
    word's timing (e.g. "хрипло" on a bad zero-shot clone). A prior hypothesis
    (classical jitter/shimmer/HNR voice-quality metrics via parselmouth, the same
    kind of per-utterance acoustic score) was tested on the same 10 samples FIRST
    and showed no separation at all -- group means for jitter/shimmer/HNR were
    within noise of each other, and on the cleanest matched pair available (same
    voice/reference/text, only sampling params differed) the metrics pointed the
    *wrong* direction relative to the user's verdict. Not retried here; use this
    duration-based check instead for this specific artifact class.

    This is a narrow, evidence-based signal for one artifact class on a small
    (n=10) validation set, not a general quality score -- treat a flag here the
    same way as `check_text_fidelity`'s low-confidence flags: "worth listening to",
    not "confirmed broken", and a clean report doesn't mean the file has no other
    problems (voice-quality issues this check can't see at all).
    """
    model = _get_model()
    segments, _ = model.transcribe(str(audio_path), language="ru", word_timestamps=True)
    words = [w for seg in segments for w in seg.words]

    rates = []  # (word, start, end, seconds_per_char)
    for w in words:
        text = re.sub(r"[^\wа-яё]", "", w.word.lower())
        dur = w.end - w.start
        if len(text) >= 2 and dur > 0:
            rates.append((w.word.strip(), w.start, w.end, dur / len(text)))

    if len(rates) < 5:
        return []  # too few words for a per-file robust baseline to mean anything

    values = np.array([r[3] for r in rates])
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) or 1e-6
    issues: list[QCIssue] = []
    for word, start, end, rate in rates:
        z = (rate - median) / (1.4826 * mad)
        if z > mad_multiplier:
            issues.append(
                QCIssue(
                    kind="stretched_word",
                    start=start,
                    end=end,
                    detail=f"{word!r} spoken at {rate:.3f}s/char, {z:.1f}x this file's own MAD above "
                    f"its median pace -- possible stretched-word/robotic artifact, spot check by ear",
                )
            )
    return issues


def scan_final_audio(audio_path: Path, expected_text: str, expected_pauses_ms: list[int]) -> list[QCIssue]:
    """Runs the full post-assembly QC pass: pause/silence structure (VAD) +
    text fidelity and ASR-confidence (Whisper diff) + per-word pacing outliers.
    Not a replacement for listening -- a triage pass to make listening targeted
    instead of blind.
    """
    return (
        check_pause_integrity(audio_path, expected_pauses_ms)
        + check_text_fidelity(audio_path, expected_text)
        + check_word_pacing_anomalies(audio_path)
    )


def format_qc_report(issues: list[QCIssue]) -> str:
    if not issues:
        return "QC: no issues flagged."
    lines = [f"QC: {len(issues)} issue(s) flagged -- spot-check these by ear before treating the audio as final:"]
    for issue in sorted(issues, key=lambda i: (i.start is None, i.start or 0.0)):
        loc = f"{issue.start:6.1f}s" if issue.start is not None else "   ?  "
        lines.append(f"  [{loc}] {issue.kind}: {issue.detail}")
    return "\n".join(lines)
