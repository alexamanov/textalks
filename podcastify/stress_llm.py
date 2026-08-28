"""Contextual morphology fallback for stress homographs `ruaccent` gets wrong.

`ruaccent` resolves ambiguous words (multiple valid stressed spellings,
e.g. "вечера" -> "в+ечера" genitive singular vs "вечер+а" nominative/
accusative plural) with a small NN classifier trained without full
sentence-level grammatical context. It's right most of the time but
reliably wrong on some genuinely context-dependent cases.

The dominant ambiguity pattern behind ruaccent's omograph list: nouns where
genitive singular and nominative/accusative plural are spelled identically
but stressed differently (год/года, вечер/вечера, окно/окна, ...). Which
candidate is right depends on the noun's actual grammatical case+number *as
used in this sentence* — not just its bare spelling.

`natasha`'s `NewsMorphTagger` gives that directly: a proper contextual
morphological tagger (trained on tagged corpora), not a guess. Feeding it
the whole sentence gets back Case/Number/Gender for the specific token as
used there — e.g. "Такие вечера" tags "вечера" as Nom/Plur/Masc, while "До
вечера" tags it Gen/Sing/Masc. No prompting, no LLM call, no per-word
allowlist, and no room for the model to just default to one answer
regardless of context (which happened with both LLM sizes we tried under a
naive "pick candidate 1 or 2" framing).

Mapping grammatical number to the right candidate spelling depends on
gender, in opposite directions:

  - Masculine nouns (год, вечер, дом, берег, ...) keep the nominative
    singular's stem stress in the genitive singular, and shift stress to the
    ending in the plural: "г+ода" (of the year) vs "год+а" (years).
  - Neuter nouns (окно, место, письмо, ...) are the mirror image — their
    nominative singular is already end-stressed, that stays in the genitive
    singular, and the *plural* is what shifts stress back to the stem:
    "окн+а" (of the window, singular) vs "+окна" (windows, plural).

An earlier version used an LLM (Vikhr-7B) to *guess* singular-vs-plural from
a prompt, then a single suffix-based rule ("ending stress = always plural")
to map that to a candidate. The suffix rule broke a real case — it doesn't
know окно's pattern is reversed from год's — and even after fixing the
mapping to be gender-aware, the LLM step remained a probabilistic guess
where this module can now just ask a real tagger instead. The LLM is kept
available (`disambiguate_llm`) as a documented fallback/reference, not
called by default.

Only invoked for words `ruaccent` itself already flags as ambiguous (present
in its `omographs` dictionary with 2+ candidates) — not a general grammar
checker, just a tiebreaker for known hard cases.
"""

VOWELS = set("аоиеёэыуюя")

_segmenter = None
_morph_tagger = None


def _get_tagger():
    global _segmenter, _morph_tagger
    if _morph_tagger is None:
        from natasha import NewsEmbedding, NewsMorphTagger, Segmenter

        _segmenter = Segmenter()
        _morph_tagger = NewsMorphTagger(NewsEmbedding())
    return _segmenter, _morph_tagger


def _token_grammar(sentence: str, word: str) -> tuple[str, str] | None:
    """Returns (gender, number) — natasha's own tag strings, e.g. ('Masc',
    'Plur') — for `word` as actually used in `sentence`, or None if the word
    isn't found or isn't tagged as a noun with both features present.
    """
    from natasha import Doc

    segmenter, morph_tagger = _get_tagger()
    doc = Doc(sentence)
    doc.segment(segmenter)
    doc.tag_morph(morph_tagger)

    word_lower = word.lower()
    for token in doc.tokens:
        if token.text.lower() == word_lower and token.pos == "NOUN":
            feats = token.feats or {}
            gender, number = feats.get("Gender"), feats.get("Number")
            if gender and number:
                return gender, number
    return None


def _is_ending_stressed(candidate: str) -> bool:
    """True if the LAST vowel in the word is the stressed one."""
    plus_pos = candidate.find("+")
    if plus_pos == -1:
        return False
    after_plus = candidate[plus_pos + 1 :]
    return not any(ch in VOWELS for ch in after_plus[1:])


def omograph_candidates(word: str, accentizer) -> list[str] | None:
    """Returns `word`'s candidate stress spellings from ruaccent's omograph
    dict, restricted to cases that look like the genitive-singular vs
    nominative/accusative-plural stress-shift pattern (both candidates end
    in the same "-а"/"-я", ruling out unrelated ambiguity like verb forms —
    "спешили", "просыпался" — that also happen to have 2 dictionary
    candidates but aren't about grammatical number at all).
    """
    word = word.lower()
    candidates = accentizer.omographs.get(word)
    if not candidates or len(candidates) != 2:
        return None
    if word.endswith(("ся", "сь")):
        return None
    if not all(c.endswith(("а", "я")) for c in candidates):
        return None
    return candidates


def disambiguate(sentence: str, word: str, candidates: list[str]) -> str:
    """Picks the candidate matching the word's grammatical number in
    `sentence`, using natasha's contextual morphological tagger.

    Falls back to ruaccent's own first candidate if the word can't be found/
    tagged, its gender isn't masculine or neuter, or the candidates don't
    split cleanly into an ending-stressed vs root-stressed pair — same
    behavior as not having this layer at all, so failure here is never worse
    than the pre-tagger baseline.
    """
    ending_stressed = [c for c in candidates if _is_ending_stressed(c)]
    root_stressed = [c for c in candidates if not _is_ending_stressed(c)]
    if not ending_stressed or not root_stressed:
        return candidates[0]  # not a singular/plural stress-shift pair — can't use this heuristic

    grammar = _token_grammar(sentence, word)
    if grammar is None:
        return candidates[0]
    gender, number = grammar
    if gender not in ("Masc", "Neut"):
        return candidates[0]

    is_plural = number == "Plur"
    if gender == "Masc":
        return ending_stressed[0] if is_plural else root_stressed[0]
    return root_stressed[0] if is_plural else ending_stressed[0]  # Neut: reversed pattern
