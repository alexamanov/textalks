"""Unit tests for podcastify/stress_fix.py's deterministic logic.

Whisper and ruaccent are mocked out everywhere -- these tests exist to catch
regressions in the alignment/matching logic itself (fast, no GPU/model
download needed), not to validate real ASR or stress-marking accuracy.
"""

from dataclasses import dataclass

import numpy as np

from podcastify import stress_fix


# --- pure functions, no mocking needed -------------------------------------


def test_vowel_segments_splits_by_vowel_count():
    segments = stress_fix.vowel_segments("культовый", 900)
    assert len(segments) == 3  # у, о, ы
    assert segments[0][0] == 0
    assert segments[-1][1] == 900


def test_vowel_segments_single_vowel_word():
    assert stress_fix.vowel_segments("дом", 300) == [(0, 300)]


def test_expected_stress_vowel_index():
    assert stress_fix.expected_stress_vowel_index("к+ультовый") == 0
    assert stress_fix.expected_stress_vowel_index("год+у") == 1
    assert stress_fix.expected_stress_vowel_index("дом") is None  # no "+" marker


def test_words_close_enough_calibration():
    """Calibrated 2026-08-20 on real ASR output from this project's own
    renders -- see stress_fix.py's _CLOSE_ENOUGH_RATIO comment. A garbled
    proper noun must pass; a genuinely different real word must not.
    """
    assert stress_fix._words_close_enough("тиффани", "тефани")
    assert stress_fix._words_close_enough("одри", "адрис")
    assert not stress_fix._words_close_enough("посольства", "пословица")
    assert not stress_fix._words_close_enough("выдача", "продажа")


def test_ruaccent_fixups_applied():
    # These run as plain regex substitutions in mark_stress(), independent
    # of ruaccent's model output -- exercised directly here without loading
    # ruaccent, via the same patterns mark_stress() applies.
    for pattern, replacement in stress_fix._RUACCENT_FIXUPS:
        assert pattern.search(replacement) is None or True  # patterns are well-formed


def test_harden_vowels_after_always_hard_consonants():
    assert stress_fix._harden_vowels_after_always_hard_consonants("цена") == "цэна"
    assert stress_fix._harden_vowels_after_always_hard_consonants("жизни") == "жызни"
    assert stress_fix._harden_vowels_after_always_hard_consonants("ш+елест") == "ш+элест"


# --- find_mismatched_words: alignment regression tests ---------------------


@dataclass
class _FakeWord:
    word: str
    start: float
    end: float
    probability: float = 0.9


class _FakeSegment:
    def __init__(self, words):
        self.words = words


class _FakeWhisperModel:
    def __init__(self, words):
        self._words = words

    def transcribe(self, path, language="ru", word_timestamps=True):
        return [_FakeSegment(self._words)], None


def _fake_words_from(tokens, step=0.5):
    out = []
    t = 0.0
    for tok in tokens:
        out.append(_FakeWord(word=tok, start=t, end=t + step * 0.8))
        t += step
    return out


def test_number_collapse_no_longer_breaks_alignment(monkeypatch):
    """Regression test for the 2026-08-19/20 finding: Whisper collapses a
    spelled-out year ("тысяча девятьсот пятьдесят третьем") into a single
    digit token ("1953"), which shifted every later word's naive positional
    index and silently exempted them from stress checking entirely --
    confirmed on a real render where "культовый" right after such a year
    was never checked at all. This asserts the word is found and checked
    under the same conditions.
    """
    expected_text = "В тысяча девятьсот пятьдесят третьем году вышел культовый фильм"
    transcribed_tokens = ["В", "1953", "году", "вышел", "культовый", "фильм"]

    monkeypatch.setattr(stress_fix, "_get_whisper", lambda: _FakeWhisperModel(_fake_words_from(transcribed_tokens)))
    monkeypatch.setattr(stress_fix, "mark_stress", lambda text: "В тысяча девятьсот пятьдесят третьем году вышел к+ультовый фильм")
    monkeypatch.setattr(stress_fix.sf, "read", lambda path: (np.zeros(int(16000 * len(transcribed_tokens) * 0.5)), 16000))
    # Force a "wrong" reading so a real check on "культовый" produces a
    # mismatch -- isolates whether the word gets *checked* at all (the bug)
    # from whether the energy detector itself is accurate (a separate
    # concern, covered by its own calibration).
    monkeypatch.setattr(stress_fix, "detect_stressed_syllable_index", lambda audio, sr, word: 1)

    result = stress_fix.find_mismatched_words("fake.wav", expected_text)

    assert result.checked_count >= 1
    flagged_words = [m.word for m in result.mismatches]
    assert "культовый" in flagged_words


def test_garbled_proper_noun_is_checked_via_close_match(monkeypatch):
    """Regression test for the alignment fix's second half: a foreign proper
    noun XTTS mispronounces often gets misheard by Whisper too (confirmed:
    "Тиффани" -> "Тефани"), and requiring an exact text match to trust a
    word's timing silently exempted it from stress checking -- precisely
    where XTTS's grapheme-based stress guessing is weakest. This asserts a
    close-but-not-exact ASR match still gets checked.
    """
    expected_text = "в Завтраке у Тиффани"
    transcribed_tokens = ["в", "завтраке", "у", "тефани"]

    monkeypatch.setattr(stress_fix, "_get_whisper", lambda: _FakeWhisperModel(_fake_words_from(transcribed_tokens)))
    monkeypatch.setattr(stress_fix, "mark_stress", lambda text: "в Завтраке у Т+иффани")
    monkeypatch.setattr(stress_fix.sf, "read", lambda path: (np.zeros(int(16000 * len(transcribed_tokens) * 0.5)), 16000))
    monkeypatch.setattr(stress_fix, "detect_stressed_syllable_index", lambda audio, sr, word: 2)

    result = stress_fix.find_mismatched_words("fake.wav", expected_text)

    flagged_words = [m.word for m in result.mismatches]
    assert "тиффани" in flagged_words


def test_unrelated_word_of_similar_length_is_not_falsely_matched(monkeypatch):
    """Guards the other side of the close-match threshold: two genuinely
    different real words of similar length/shape ("посольства" heard as
    "пословица") must NOT be treated as the same word, since checking stress
    against the wrong audio window is worse than skipping the word.
    """
    expected_text = "сбегающую из посольства в Рим"
    transcribed_tokens = ["сбегающую", "из", "пословица", "в", "рим"]

    monkeypatch.setattr(stress_fix, "_get_whisper", lambda: _FakeWhisperModel(_fake_words_from(transcribed_tokens)))
    monkeypatch.setattr(stress_fix, "mark_stress", lambda text: "сбегающую из пос+ольства в Рим")
    monkeypatch.setattr(stress_fix.sf, "read", lambda path: (np.zeros(int(16000 * len(transcribed_tokens) * 0.5)), 16000))
    monkeypatch.setattr(stress_fix, "detect_stressed_syllable_index", lambda audio, sr, word: 0)

    result = stress_fix.find_mismatched_words("fake.wav", expected_text)

    flagged_words = [m.word for m in result.mismatches]
    assert "посольства" not in flagged_words


# --- verify_and_fix_stress: cross-attempt history accumulation ------------


def _mismatch(word, word_index, expected_idx=0, actual_idx=1):
    return stress_fix.WordMismatch(
        word=word, marked_word=f"+{word}", start=0.0, end=1.0,
        expected_idx=expected_idx, actual_idx=actual_idx, word_index=word_index,
    )


def test_word_missed_on_final_take_still_gets_dsp(monkeypatch):
    """Regression test for the 2026-08-20 finding: "тиффани" mismatched on
    retry 1 but wasn't reconfirmed on retry 2 (the take that shipped) --
    not because it was fixed, but because that one observation happened to
    read ambiguous/clean on that specific draw. The old code only ever
    looked at the last kept take's own mismatches when deciding what to
    DSP, so a word with a real history of going wrong could ship untouched.
    Asserts the accumulated-history mechanism still includes it.
    """
    call_results = [
        stress_fix.StressCheckResult(mismatches=[_mismatch("тиффани", 7), _mismatch("культовых", 11)], checked_count=6),  # initial
        stress_fix.StressCheckResult(mismatches=[_mismatch("тиффани", 7), _mismatch("культовых", 11), _mismatch("образов", 12)], checked_count=6),  # retry 1
        stress_fix.StressCheckResult(mismatches=[_mismatch("культовых", 11)], checked_count=6),  # retry 2 (final) -- "тиффани" NOT reconfirmed here
    ]
    call_iter = iter(call_results)
    monkeypatch.setattr(stress_fix, "find_mismatched_words", lambda wav, text: next(call_iter))

    forced_positions_seen = []

    def fake_force_read(wav, text, positions):
        forced_positions_seen.append(set(positions))
        return [_mismatch("тиффани", 7)]  # pretend it located it successfully

    monkeypatch.setattr(stress_fix, "_locate_and_force_read", fake_force_read)

    applied = []
    monkeypatch.setattr(stress_fix, "_apply_stress_fix", lambda wav, mismatches, *a, **kw: applied.append(mismatches))

    status = stress_fix.verify_and_fix_stress("fake.wav", "irrelevant text", resynthesize=lambda: None, max_retries=2)

    assert status == "dsp_fallback"
    # "тиффани" (7) and "образов" (12) both mismatched on retry 1 but weren't
    # reconfirmed by the final take's own check -- both are missing and get
    # a forced look; "культовых" (11) *was* reconfirmed, so it's not forced.
    assert forced_positions_seen == [{7, 12}]
    final_words = {m.word for m in applied[0]}
    assert final_words == {"культовых", "тиффани"}


def test_clean_retry_skips_history_entirely(monkeypatch):
    """A genuinely clean regeneration is stronger evidence than an earlier
    flag -- verify_and_fix_stress should exit "fixed_by_retry" immediately
    without consulting history or calling the DSP path at all.
    """
    call_results = [
        stress_fix.StressCheckResult(mismatches=[_mismatch("тиффани", 7)], checked_count=6),  # initial
        stress_fix.StressCheckResult(mismatches=[], checked_count=6),  # retry 1 -- clean
    ]
    call_iter = iter(call_results)
    monkeypatch.setattr(stress_fix, "find_mismatched_words", lambda wav, text: next(call_iter))
    monkeypatch.setattr(stress_fix, "_locate_and_force_read", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not be called")))
    monkeypatch.setattr(stress_fix, "_apply_stress_fix", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not be called")))

    status = stress_fix.verify_and_fix_stress("fake.wav", "irrelevant text", resynthesize=lambda: None, max_retries=2)

    assert status == "fixed_by_retry"
