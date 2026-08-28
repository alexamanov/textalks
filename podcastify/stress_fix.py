"""General automatic stress-correction pass for synthesized Russian speech.

XTTS-v2 has no stress-mark input channel at all (confirmed: both a combining
accent and ruaccent's "+" convention tokenize to `[UNK]`, see
wiki/xtts-lora-finetuning-4gb.md) and deterministically mis-stresses certain
words regardless of sampling (confirmed across 8 regenerations at varied
temperature — same wrong syllable every time). So instead of fixing the
model's pronunciation, this detects mis-stressed words after the fact and
corrects them:

  1. `ruaccent` marks the expected stressed vowel in the input text.
  2. Whisper word-timestamps locate each word's audio span in the XTTS output.
  3. The word's audio is divided into exactly `vowel_count` contiguous
     segments, proportional to each vowel's character position in the word
     (a crude constant-speaking-rate assumption, not true forced alignment —
     but it guarantees the segment count always matches the vowel count,
     which an energy-peak-counting approach could not: a sonorant consonant
     like "л" carries enough of its own energy to register as a spurious
     extra "syllable" and silently misalign every index after it).
  4. Each segment's energy tells us which one XTTS actually stressed.
  5. On a mismatch, the word's own audio is reshaped **in place** — the
     correct segment gets a small gain/duration/pitch boost, the wrongly
     emphasized one gets pulled down — rather than splicing in audio from a
     different synthesizer.

An earlier version resynthesized the word via Silero (which does understand
stress marks) and voice-converted it onto the target speaker before splicing
it in. That produced two compounding artifacts no amount of loudness/
crossfade tuning fixed: a spectral seam at the join (two genuinely different
synthesis sources meeting, even after voice conversion), and — because
Whisper's word boundaries are only approximately aligned to the true audio —
occasional stutter where the crossfade region overlapped the *original*
word's own onset with the patched word's onset ("заЗаварили"). Reshaping the
same continuous recording in place has no join point, so neither failure
mode is possible.

This is a general mechanism — it runs on whatever text/word appears, not a
lookup table of known-bad words — but it only catches what its components
can catch: `ruaccent`'s dictionary/model coverage, and the character-position
segmentation's rough approximation of true syllable timing (works reasonably
for short, evenly-paced words; not validated against every phonetic edge
case — fast speech, unusual consonant clusters, etc. could throw off the
proportional mapping).
"""

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import butter, sosfiltfilt

VOWELS = set("аоиеёэыуюя")
BANDPASS_HZ = (200, 2000)  # vowel-formant region — de-emphasizes consonant/fricative bursts
CONFIDENCE_MARGIN_FRAC = 0.15  # top/runner-up energy gap required to trust a stress reading

_whisper_model: WhisperModel | None = None
_ruaccent = None


def _get_whisper() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")
    return _whisper_model


def _get_ruaccent():
    global _ruaccent
    if _ruaccent is None:
        from ruaccent import RUAccent

        _ruaccent = RUAccent()
        # big_poetry over turbo2/tiny: per ruaccent's own published metrics, the
        # bigger omograph classifier is meaningfully more accurate (0.97 vs the
        # faster tiers) — confirmed here too: turbo2 mis-stressed "спешили"
        # ("спЕшили") and "просыпался" (picked the wrong lemma, "spilled" instead
        # of "woke up"); big_poetry gets both right out of the box.
        _ruaccent.load(omograph_model_size="big_poetry", use_dictionary=True, device="CPU")
    return _ruaccent


# ruaccent's yo-homograph *model* (not a static dict, so not fixable via
# custom_dict/custom_homographs) reliably misreads plain "небо" (sky) as
# needing the rare "нёбо" (palate) reading — confirmed twice on unrelated
# weather/sky sentences. "нёбо" is rare enough in normal text that reverting
# every occurrence back to "небо" is a safe, net-positive correction for our
# use case, even though it would be wrong in the rare genuine palate context.
#
# "года"/"году" are resolved by the *omograph* classifier before `_process_accent`
# ever consults `self.accents` (it skips words that already contain "+"), so a
# `custom_dict` override never gets a chance to run — the omograph model picks
# between its own candidates ('г+оду' vs 'год+у') and, for this word, reliably
# picks wrong. "в этом году" almost always takes final stress in real usage.
#
# Same yo-homograph false-positive class as "небо"→"нёбо": ruaccent's model
# reliably turns "недалеко" into "недал+ёко" — "недалёко" isn't a real
# alternation, standard pronunciation is plain "е" stressed on the final "о"
# ("недалек+о"). Found 2026-08-02 during round-4 blind A/B listening.
_RUACCENT_FIXUPS = [
    (re.compile(r"\bн\+?ёбо\b", re.IGNORECASE), "н+ебо"),
    (re.compile(r"\bнедал\+ёко\b", re.IGNORECASE), "недалек+о"),
    (re.compile(r"\bг\+оду\b", re.IGNORECASE), "год+у"),
    # "просыпался" (woke up, from "просыпаться") vs "проС+ыпался" (was spilled,
    # from "просыпаться"/"просыпать") — a genuine homograph, but the omograph
    # classifier's answer flips depending on surrounding sentence length/content
    # (confirmed: same word, "woke up" context, gave the right answer in a short
    # sentence and the wrong one once more clauses were appended). "Woke up" is
    # by far the more common reading in ordinary prose, so default to it.
    (re.compile(r"\bпрос\+ыпался\b", re.IGNORECASE), "просып+ался"),
    # "потом" (then/afterward, adverb — the overwhelmingly common reading) vs
    # "с пОтом" (with sweat, instrumental of "пот") — doesn't end in "а"/"я" so
    # it never reaches the LLM layer's number-ambiguity heuristic; ruaccent's
    # own omograph classifier defaults to the rare instrumental reading.
    (re.compile(r"\bп\+отом\b", re.IGNORECASE), "пот+ом"),
]


def _apply_case_and_punct(old_marked_word: str, candidate: str, orig_word: str) -> str:
    """Carries the surrounding punctuation/capitalization from ruaccent's own
    marked word over onto a replacement candidate (ruaccent's output and the
    candidate dict entries are otherwise both lowercase, unpunctuated).
    """
    prefix = re.match(r"^[^\wа-яё]*", old_marked_word, re.IGNORECASE).group()
    suffix = re.search(r"[^\wа-яё]*$", old_marked_word, re.IGNORECASE).group()
    core = candidate
    if orig_word and orig_word[0].isupper():
        core = core[0].upper() + core[1:]
    return prefix + core + suffix


# "е"/"и" after ц/ж/ш are systematically pronounced closer to "э"/"ы" in
# standard Russian — these three consonants are structurally always hard
# (unlike the borrowed-word case, ц/ж/ш's hardness never varies by word), so
# this is a safe general spelling substitution, not a per-lemma exception
# list. XTTS is grapheme-based and default-reads "е"/"и" with the
# soft-consonant vowel quality it saw more often in training; writing
# "э"/"ы" removes the ambiguity rather than asking the model to infer it
# from three specific letters. Distinct from the *loanword* е/э issue
# ("тест" vs "теннис" vs "кафе" — lexically arbitrary per borrowed word, no
# general rule applies, would need a per-lemma dictionary) documented as a
# separate, unfixed limitation in xtts-lora-finetuning-4gb.md.
#
# Must run AFTER ruaccent's own stress marking, not before (this was a real,
# previously-shipped bug for the "е" rule alone — found 2026-08-01 while
# adding "и"): ruaccent's dictionary/model lookup expects standard spelling.
# Feeding it "цэна" instead of "цена" made it place stress on the wrong
# vowel ("ц+эна" instead of the correct "цен+а") — confirmed on multiple
# words (цена, жена). Applying the substitution to the *already-marked*
# text instead only changes what XTTS sees, without confusing ruaccent's own
# analysis. The optional "+" in the pattern handles the case where the
# targeted vowel is itself the stressed one (ruaccent inserts "+" between
# the consonant and the vowel, e.g. "ш+елест").
_HARD_CONSONANT_VOWEL = re.compile(r"([цжшЦЖШ])(\+?)([еиЕИ])")
_HARD_CONSONANT_REPLACEMENTS = {"е": "э", "и": "ы", "Е": "Э", "И": "Ы"}


def _harden_vowels_after_always_hard_consonants(text: str) -> str:
    return _HARD_CONSONANT_VOWEL.sub(
        lambda m: m.group(1) + m.group(2) + _HARD_CONSONANT_REPLACEMENTS[m.group(3)], text
    )


def mark_stress(text: str, use_llm: bool = True) -> str:
    """ruaccent.process_all(), with known-bad ruaccent outputs corrected —
    first (if `use_llm`) via natasha's contextual morphological tagger for
    words ruaccent itself flags as grammatically ambiguous (see
    stress_llm.py), then via fixed regex patches for its non-contextual
    bugs. The regex patches run last and so always win: they're
    hand-verified fixes for specific words, while the tagger-driven pick,
    though far more reliable than the LLM-guess it replaced, isn't
    something we've verified exhaustively.
    """
    accentizer = _get_ruaccent()
    marked = accentizer.process_all(text)

    if use_llm:
        orig_words = text.split()
        marked_words = marked.split()
        if len(orig_words) == len(marked_words):
            from . import stress_llm

            for i, orig_word in enumerate(orig_words):
                clean = _normalize_word(orig_word)
                candidates = stress_llm.omograph_candidates(clean, accentizer)
                if candidates:
                    choice = stress_llm.disambiguate(text, clean, candidates)
                    marked_words[i] = _apply_case_and_punct(marked_words[i], choice, orig_word)
            marked = " ".join(marked_words)

    for pattern, replacement in _RUACCENT_FIXUPS:
        # Preserve the matched text's capitalization (e.g. sentence-initial
        # "Нёбо" -> "Небо", not lowercase "небо") — found 2026-08-02 while
        # building round-4 eval sentences: the "небо" fixup silently dropped
        # both the capital letter and the stress mark, which would have made
        # it a useless (unmarked) test case.
        marked = pattern.sub(
            lambda m, r=replacement: r[0].upper() + r[1:] if m.group(0)[0].isupper() else r, marked
        )

    # Phonetic respelling for TTS input only — must run last, after ruaccent's
    # own analysis is done (see _harden_vowels_after_always_hard_consonants).
    marked = _harden_vowels_after_always_hard_consonants(marked)

    return marked


def _normalize_word(word: str) -> str:
    # Whisper's Russian output almost never uses "ё" (transcribes it as "е"),
    # so without folding them together a word like "тёплая" never matches
    # its own transcription "теплая" and silently drops out of checking.
    return re.sub(r"[^\wа-яё]", "", word.lower()).replace("ё", "е")


def expected_stress_vowel_index(marked_word: str) -> int | None:
    """Given a ruaccent-marked word like 'завар+или', returns the 0-based index
    (among that word's vowels) of the stressed vowel. None if unmarked (single
    syllable / no ambiguity ruaccent felt the need to mark).
    """
    plus_pos = marked_word.find("+")
    if plus_pos == -1:
        return None
    before = marked_word[:plus_pos].lower()
    return sum(1 for ch in before if ch in VOWELS)


def _bandpass_rms(audio: np.ndarray, sr: int) -> float:
    if sr > 4000:
        sos = butter(4, list(BANDPASS_HZ), btype="bandpass", fs=sr, output="sos")
        filtered = sosfiltfilt(sos, audio)
    else:
        filtered = audio
    return float(np.sqrt(np.mean(filtered.astype(np.float64) ** 2))) if len(filtered) else 0.0


def vowel_segments(word: str, total_len: int) -> list[tuple[int, int]]:
    """Splits `total_len` samples into one contiguous segment per vowel in
    `word`, with boundaries at the midpoint between consecutive vowels'
    character positions (proportionally mapped to the sample axis).

    Always returns exactly `vowel_count` segments by construction — the
    guarantee an energy-peak-counting approach can't make, since detected
    peaks and true vowel count don't always agree.
    """
    n_chars = len(word)
    vowel_positions = [i for i, ch in enumerate(word) if ch in VOWELS]
    if not vowel_positions or n_chars == 0:
        return [(0, total_len)]

    boundaries = [0]
    for a, b in zip(vowel_positions, vowel_positions[1:]):
        mid_char = (a + b) / 2
        boundaries.append(int(round(mid_char / n_chars * total_len)))
    boundaries.append(total_len)
    return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]


def detect_stressed_syllable_index(word_audio: np.ndarray, sr: int, word: str) -> int | None:
    """Finds which vowel-segment is most prominent (loudest, in the vowel
    band). Returns None when the result isn't confident enough to act on —
    missing a real error is safe (word is left alone); a false positive
    means "correcting" a word that didn't need it, which is worse.
    """
    segments = vowel_segments(word, len(word_audio))
    if len(segments) < 2:
        return None
    energies = np.array([_bandpass_rms(word_audio[s:e], sr) for s, e in segments])
    if np.max(energies) <= 0:
        return None
    order = np.argsort(energies)[::-1]
    top, runner_up = energies[order[0]], energies[order[1]]
    if (top - runner_up) / top < CONFIDENCE_MARGIN_FRAC:
        return None  # too close to call — don't act on an ambiguous read
    return int(order[0])


@dataclass
class WordMismatch:
    word: str
    marked_word: str
    start: float
    end: float
    expected_idx: int
    actual_idx: int
    # Position in expected_text.split() -- stable across resynthesis attempts
    # (the text doesn't change, only the audio), unlike start/end which are
    # specific to whichever audio produced this reading. Lets
    # verify_and_fix_stress track "this word has mismatched before" across
    # retries even when a later attempt's own check doesn't reconfirm it.
    word_index: int


@dataclass
class StressCheckResult:
    mismatches: list[WordMismatch]
    # How many words were actually multi-syllable, ASR-matched, and confidently
    # read (i.e. eligible to be judged right or wrong) — the denominator for an
    # accuracy score. `len(mismatches)` alone can't tell "1 wrong out of 2
    # checked" from "1 wrong out of 20", which matters for podcastify/stress_eval.py.
    checked_count: int


# Minimum difflib.SequenceMatcher.ratio() for a same-count "replace" block to
# be trusted as the same word, garbled/mispronounced, rather than a genuinely
# different word that happens to sit in the same position. Calibrated on real
# ASR output from this project's renders: "тиффани"/"тефани" (0.769, XTTS's
# own mangled "Тиффани") and "одри"/"адрис" (0.667, a real word-boundary
# slip onto the next word) must pass; "посольства"/"пословица" (0.632, a
# genuinely different word) must not. 0.65 sits in the gap between them.
_CLOSE_ENOUGH_RATIO = 0.65


def _words_close_enough(expected: str, heard: str) -> bool:
    return difflib.SequenceMatcher(None, expected, heard).ratio() >= _CLOSE_ENOUGH_RATIO


def _align_words_with_audio(wav_path: Path, expected_text: str):
    """Shared alignment step for find_mismatched_words() and
    _locate_and_force_read(): maps each expected word's position to its
    Whisper word-timestamp entry in wav_path's own transcription.

    Uses LCS matching blocks (difflib) instead of a naive word[i]<->
    transcribed[i] positional assumption. Confirmed on a real render:
    Whisper collapses a spelled-out number run ("тысяча девятьсот пятьдесят
    третьем") into a single digit token ("1953"), which shifts every later
    word's index in the transcription -- a naive positional check silently
    exempts every word after the first number in a sentence from stress
    checking at all (a real miss: "культовый" right after such a year went
    unchecked and unfixed). difflib recovers the correct pairing across that
    kind of insertion/deletion. Equal-length "replace" blocks (same word
    count, different text) are also kept, gated by `_words_close_enough`,
    since a garbled proper noun ("Тиффани" heard as "Тефани") is exactly the
    kind of mispronunciation this check exists to catch -- exact-match-only
    would silently exempt foreign names, which is precisely where XTTS's
    grapheme-based stress guessing is weakest.

    Returns (plain_words, marked_words, aligned, transcribed, audio, sr).
    """
    marked_text = mark_stress(expected_text)
    marked_words = marked_text.split()
    plain_words = [_normalize_word(w) for w in expected_text.split()]

    model = _get_whisper()
    segments, _ = model.transcribe(str(wav_path), language="ru", word_timestamps=True)
    transcribed = [w for seg in segments for w in seg.words]
    transcribed_norm = [_normalize_word(w.word) for w in transcribed]

    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    matcher = difflib.SequenceMatcher(a=plain_words, b=transcribed_norm, autojunk=False)
    aligned: dict[int, int] = {}
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(a2 - a1):
                aligned[a1 + offset] = b1 + offset
        elif tag == "replace" and (a2 - a1) == (b2 - b1):
            for offset in range(a2 - a1):
                if _words_close_enough(plain_words[a1 + offset], transcribed_norm[b1 + offset]):
                    aligned[a1 + offset] = b1 + offset

    return plain_words, marked_words, aligned, transcribed, audio, sr


def find_mismatched_words(wav_path: Path, expected_text: str) -> StressCheckResult:
    plain_words, marked_words, aligned, transcribed, audio, sr = _align_words_with_audio(wav_path, expected_text)

    mismatches = []
    checked_count = 0
    for i, marked in enumerate(marked_words):
        expected_idx = expected_stress_vowel_index(marked)
        if expected_idx is None or i not in aligned:
            continue
        plain = plain_words[i]
        if sum(1 for ch in plain if ch in VOWELS) < 2:
            continue  # single-syllable word — no ambiguity possible
        w = transcribed[aligned[i]]
        start_sample, end_sample = int(w.start * sr), int(w.end * sr)
        word_audio = audio[start_sample:end_sample]
        if len(word_audio) < int(0.05 * sr):
            continue
        actual_idx = detect_stressed_syllable_index(word_audio, sr, plain)
        if actual_idx is None:
            continue  # too ambiguous a read to trust either way — not counted
        checked_count += 1
        if actual_idx != expected_idx:
            mismatches.append(
                WordMismatch(
                    word=plain, marked_word=marked, start=w.start, end=w.end,
                    expected_idx=expected_idx, actual_idx=actual_idx, word_index=i,
                )
            )
    return StressCheckResult(mismatches=mismatches, checked_count=checked_count)


def _locate_and_force_read(wav_path: Path, expected_text: str, word_positions: set[int]) -> list["WordMismatch"]:
    """For specific word positions that mismatched on an *earlier*
    resynthesis attempt but weren't reconfirmed by the normal confidence-
    gated check on this audio, locates them here and reads the loudest
    vowel segment even at low confidence.

    Built after a confirmed real case: "тиффани" mismatched on retry 1 but
    not on retry 2 (the take that shipped) -- not because it was actually
    fixed, but because that one ASR+energy observation happened to read
    ambiguous/clean on that specific draw, and the DSP-fallback decision
    only ever looked at the last kept take, so the word shipped unfixed
    despite a documented history of going wrong. A word with that history
    has already earned scrutiny a single ambiguous reading on the final
    take shouldn't waive -- this is deliberately less conservative than
    find_mismatched_words()'s normal "too ambiguous, leave it alone" rule,
    used only for these repeat-offender positions, not general checking.
    """
    plain_words, marked_words, aligned, transcribed, audio, sr = _align_words_with_audio(wav_path, expected_text)

    forced = []
    for i in word_positions:
        if i not in aligned:
            continue
        marked = marked_words[i]
        expected_idx = expected_stress_vowel_index(marked)
        if expected_idx is None:
            continue
        plain = plain_words[i]
        w = transcribed[aligned[i]]
        start_sample, end_sample = int(w.start * sr), int(w.end * sr)
        word_audio = audio[start_sample:end_sample]
        if len(word_audio) < int(0.05 * sr):
            continue
        segments = vowel_segments(plain, len(word_audio))
        if len(segments) < 2:
            continue
        energies = np.array([_bandpass_rms(word_audio[s:e], sr) for s, e in segments])
        if np.max(energies) <= 0:
            continue
        actual_idx = int(np.argmax(energies))  # best-effort, no confidence-margin gate
        if actual_idx != expected_idx:
            forced.append(
                WordMismatch(
                    word=plain, marked_word=marked, start=w.start, end=w.end,
                    expected_idx=expected_idx, actual_idx=actual_idx, word_index=i,
                )
            )
    return forced


def _reshape_segment(segment: np.ndarray, sr: int, gain: float, duration_ratio: float, semitones: float) -> np.ndarray:
    """Nudges one syllable's prominence: louder/longer/higher-pitched to draw
    stress toward it, or the opposite to draw stress away. Kept small (see
    the gain/ratio/semitone constants callers use) — this is a nudge, not a
    resynthesis, and librosa's phase-vocoder stretch/shift gets audibly
    metallic if pushed far.
    """
    import librosa

    out = segment.astype(np.float64)
    if len(out) > 256 and abs(duration_ratio - 1.0) > 1e-3:
        try:
            out = librosa.effects.time_stretch(out, rate=1.0 / duration_ratio)
        except Exception:
            pass
    if len(out) > 256 and abs(semitones) > 1e-3:
        try:
            out = librosa.effects.pitch_shift(out, sr=sr, n_steps=semitones)
        except Exception:
            pass
    return out * gain


def _concat_with_crossfade(pieces: list[np.ndarray], sr: int, fade_ms: float = 8.0) -> np.ndarray:
    """Joins syllable-segment pieces with a short equal-power crossfade at each
    internal boundary. Pitch-shifting/time-stretching a segment leaves its
    edges at a different phase/amplitude than its untouched neighbor — a hard
    concatenation is audible as a click or seam even though it's all the same
    recording, just reshaped.
    """
    if len(pieces) == 1:
        return pieces[0]
    result = pieces[0]
    for nxt in pieces[1:]:
        fade_len = int(sr * fade_ms / 1000)
        fade_len = min(fade_len, len(result) // 2 or 1, len(nxt) // 2 or 1)
        if fade_len < 2:
            result = np.concatenate([result, nxt])
            continue
        t = np.linspace(0, np.pi / 2, fade_len)
        head = result[:-fade_len]
        tail = result[-fade_len:] * np.cos(t) + nxt[:fade_len] * np.sin(t)
        rest = nxt[fade_len:]
        result = np.concatenate([head, tail, rest])
    return result


def fix_stress(
    wav_path: Path,
    expected_text: str,
    gain_boost: float = 1.3,
    duration_boost: float = 1.12,
    gain_demote: float = 0.78,
    duration_demote: float = 0.9,
) -> int:
    """Detects mis-stressed words in wav_path and reshapes them in place.

    The gain_*/duration_* defaults are the original, deliberately conservative
    values (see the module docstring's account of the "осень" false-positive
    getting double-reshaped into a robotic artifact). A caller with more
    confidence in the mismatch (e.g. only reaching this after retrying the
    whole chunk and confirming the error persists, see
    verify_and_fix_stress()) can push these harder -- confirmed on real
    samples that gain_boost=1.7/duration_boost=1.15/gain_demote=0.55/
    duration_demote=0.88 still doesn't corrupt transcribable content, though
    it still only flips the detector's verdict in about 1 of 4 cases tested,
    not a reliable fix even at that strength.

    Returns the number of words patched.
    """
    mismatches = find_mismatched_words(wav_path, expected_text).mismatches
    return _apply_stress_fix(wav_path, mismatches, gain_boost, duration_boost, gain_demote, duration_demote)


def _apply_stress_fix(
    wav_path: Path,
    mismatches: list["WordMismatch"],
    gain_boost: float,
    duration_boost: float,
    gain_demote: float,
    duration_demote: float,
) -> int:
    """Reshapes a caller-supplied list of mismatches in place. Split out from
    fix_stress() so verify_and_fix_stress() can pass a combined list (this
    take's own confirmed mismatches plus any historically-flagged words
    force-read via _locate_and_force_read()) instead of only whatever a
    fresh find_mismatched_words() call on the final take alone would find.
    """
    if not mismatches:
        return 0

    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    patched_count = 0
    # Process from the end backward: reshaping changes word duration slightly,
    # which would shift the (already-computed) start/end of every mismatch
    # after it. Going in reverse means only audio past the current edit point
    # shifts, and we're done touching that region already.
    for m in sorted(mismatches, key=lambda x: x.start, reverse=True):
        start_sample, end_sample = int(m.start * sr), int(m.end * sr)
        word_audio = audio[start_sample:end_sample]
        segments = vowel_segments(m.word, len(word_audio))
        if m.expected_idx >= len(segments) or m.actual_idx >= len(segments):
            continue

        pieces = []
        for i, (s, e) in enumerate(segments):
            seg = word_audio[s:e]
            if i == m.expected_idx:
                seg = _reshape_segment(seg, sr, gain=gain_boost, duration_ratio=duration_boost, semitones=0.0)
            elif i == m.actual_idx:
                seg = _reshape_segment(seg, sr, gain=gain_demote, duration_ratio=duration_demote, semitones=0.0)
            pieces.append(seg)
        reshaped_word = _concat_with_crossfade(pieces, sr).astype(audio.dtype)

        audio = np.concatenate([audio[:start_sample], reshaped_word, audio[end_sample:]])
        patched_count += 1

    sf.write(str(wav_path), audio, sr)
    return patched_count


# Confirmed (2026-08-18) on 4 fresh regenerations of a real production
# mismatch ("Сенат" mis-stressed in the shipped podcastify.cli zero-shot
# pipeline): 3 of 4 came back correctly stressed on a plain retry, with no
# text/parameter change at all -- XTTS's stress errors are often a stochastic
# misfire on a given take, not a deterministic per-word defect. A different
# word in the same sentence ("состоит") mis-stressed the same way in all 4/4
# retries -- a genuinely deterministic error that retrying can never fix.
# Hence: cheap retry first (catches the stochastic class for free, no audio
# reshaping risk at all), DSP reshaping only as a last resort once retries
# have shown the error survives regeneration.
DEFAULT_STRESS_FIX_RETRIES = 2


def verify_and_fix_stress(
    wav_path: Path,
    expected_text: str,
    resynthesize,
    max_retries: int = DEFAULT_STRESS_FIX_RETRIES,
) -> str:
    """Checks wav_path against expected_text for mis-stressed words; if found,
    retries regeneration in place (via `resynthesize()`, which must overwrite
    wav_path with a fresh synthesis of the same text) up to `max_retries`
    times, re-checking after each. Only if the mismatch survives every retry
    does it fall back to fix_stress()'s in-place DSP reshaping, with the
    stronger-than-default constants confirmed (see fix_stress()'s docstring)
    not to corrupt content -- applied as a last resort precisely because a
    mismatch that survives several fresh regenerations is the deterministic
    class DSP reshaping was built for, not the stochastic class retry already
    handles for free.

    Note this inherits find_mismatched_words()'s own false-positive rate: a
    mismatch that isn't actually a real error but instead a persistent
    mis-read of that word's particular audio shape would also survive every
    retry and reach the DSP fallback, which would then nudge a word that
    didn't need it -- the same risk class already accepted for fix_stress()
    on its own (see the module docstring's "осень" case). Not fully
    eliminable without a better detector; kept small/reversible by
    construction (a nudge, not a resynthesis) rather than eliminated.

    History across attempts, not just the last one: each retry produces a
    fresh, independent resynthesis, so a word can mismatch on retry 1 and
    simply not be reconfirmed on retry 2 -- not because it's actually fixed,
    but because that one ASR+energy observation happened to read
    ambiguous/clean on that specific draw. Confirmed on a real production
    case ("тиффани" mismatched on retry 1, not on the final kept retry 2,
    and the shipped audio still sounded wrong to the ear): checking only the
    last kept take let it ship untouched despite a documented history of
    going wrong. So every attempt's mismatches are accumulated by
    `word_index`, and any historically-flagged position not reconfirmed by
    the final take's own (confidence-gated) check gets a forced best-effort
    look via `_locate_and_force_read` before the DSP pass -- deliberately
    less conservative for these specific repeat-offender positions than the
    normal "too ambiguous, leave it alone" rule, on the reasoning that a
    word already shown to go wrong once has earned that extra scrutiny.
    A genuinely clean retry (zero mismatches on that attempt) still exits
    immediately as "fixed_by_retry" without consulting history -- an actual
    clean regeneration is stronger evidence than a single earlier flag.

    Returns "ok" (no mismatch found), "fixed_by_retry", or "dsp_fallback"
    (mismatch persisted through every retry; DSP reshaping was applied as a
    best-effort correction, not a guaranteed one).
    """
    initial = find_mismatched_words(wav_path, expected_text)
    if not initial.mismatches:
        return "ok"

    seen_positions = {m.word_index for m in initial.mismatches}
    last_result = initial
    for _ in range(max_retries):
        resynthesize()
        last_result = find_mismatched_words(wav_path, expected_text)
        if not last_result.mismatches:
            return "fixed_by_retry"
        seen_positions.update(m.word_index for m in last_result.mismatches)

    confirmed_positions = {m.word_index for m in last_result.mismatches}
    missing_positions = seen_positions - confirmed_positions
    extra = _locate_and_force_read(wav_path, expected_text, missing_positions) if missing_positions else []

    _apply_stress_fix(
        wav_path, last_result.mismatches + extra,
        gain_boost=1.7, duration_boost=1.15, gain_demote=0.55, duration_demote=0.88,
    )
    return "dsp_fallback"
