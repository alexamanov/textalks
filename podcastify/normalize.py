import re
from dataclasses import dataclass

import rutextnorm
from razdel import sentenize

# XTTS-v2's tokenizer hard-limits Russian input to 182 chars per inference
# call and only warns (VoiceBpeTokenizer.check_input_length), it does not
# truncate safely — text past the limit gets corrupted mid-sentence (verified
# by transcribing a real chunk that tripped the warning: a clause got dropped
# and a clause's meaning flipped). This project is Russian-only, so the
# Russian limit is used directly as the global default, with margin for
# additional characters ("+edge stress marks, expanded numbers) added after
# chunking by some callers.
MAX_CHUNK_CHARS = 160
SENTENCE_PAUSE_MS = 550
PARAGRAPH_PAUSE_MS = 900

_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[,:;—])\s+")

_PARAGRAPH_RE = re.compile(r"\n\s*\n")

# Markdown syntax gets read aloud literally by XTTS if left in ("###" comes
# out as "решётка, решётка, решётка" -- confirmed by transcribing a real
# synthesized chunk). This matters for any input, not just one script's
# output: pymupdf4llm.to_markdown (used for .pdf ingestion) emits this same
# syntax, and LLM-generated retellings sometimes add it unprompted.
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s*")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^>\s*")
_MD_BULLET_RE = re.compile(r"(?m)^[ \t]*[-*+]\s+")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|(?<!_)_(?!_)(.+?)(?<!_)_(?!_)")

# XTTS reads an un-expanded acronym as a slurred, compressed blob rather than
# either spelling it out letter-by-letter or reading real words (confirmed by
# listening to a real synthesized chunk containing "США"). Per explicit user
# preference, expand to full words rather than a letter-by-letter spelling.
# Only covers the genitive form ("Конституция США" -> "...Соединённых Штатов
# Америки") since that's the form actually seen in this project's documents so
# far -- same known-incomplete-but-good-enough tradeoff as rutextnorm's number
# handling. A different grammatical case in a future document may need this
# extended (ideally via morphological case detection, not more hardcoded forms).
_ACRONYM_EXPANSIONS = {
    "США": "Соединённых Штатов Америки",
}
_ACRONYM_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ACRONYM_EXPANSIONS) + r")\b")


def expand_acronyms(text: str) -> str:
    return _ACRONYM_RE.sub(lambda m: _ACRONYM_EXPANSIONS[m.group(1)], text)


def strip_markdown(text: str) -> str:
    """Removes Markdown syntax, keeping the underlying text.

    Heading/blockquote/bullet markers are dropped entirely (the marker
    carries no spoken content); bold/italic markers are unwrapped to their
    inner text.
    """
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_BLOCKQUOTE_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2), text)
    text = _MD_ITALIC_RE.sub(lambda m: m.group(1) or m.group(2), text)
    return text


@dataclass
class Chunk:
    text: str
    pause_after_ms: int = 0


def normalize_numbers(text: str) -> str:
    """Expands numbers/dates/units into grammatically agreeing Russian words.

    E.g. "2026 года" -> "две тысячи двадцать шестого года" (genitive ordinal),
    not a bare cardinal readout. rutextnorm isn't flawless (decimals and some
    governor-case edge cases still slip through) but it's a large step up from
    plain digit-by-digit conversion.
    """
    return rutextnorm.normalize_russian(text)


def _hard_wrap(sentence: str, max_chars: int) -> list[str]:
    """Fallback for the not-uncommon sentence that alone exceeds max_chars.

    Prefers splitting at clause boundaries (comma/colon/semicolon/em-dash) —
    where a speaker would naturally pause anyway — over blind word-count
    wrapping, so a forced split doesn't read as an arbitrary mid-thought cut.
    """
    clauses = [c for c in _CLAUSE_BOUNDARY_RE.split(sentence) if c]
    units = clauses if len(clauses) > 1 else sentence.split()
    pieces: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip()
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = unit
        else:
            current = candidate
    if current:
        pieces.append(current)
    # A single clause can itself still exceed max_chars (e.g. no commas at
    # all in an overlong sentence) — recurse down to word-level wrapping.
    result: list[str] = []
    for piece in pieces:
        if len(piece) > max_chars:
            words = piece.split()
            sub_current = ""
            for word in words:
                candidate = f"{sub_current} {word}".strip()
                if sub_current and len(candidate) > max_chars:
                    result.append(sub_current)
                    sub_current = word
                else:
                    sub_current = candidate
            if sub_current:
                result.append(sub_current)
        else:
            result.append(piece)
    return result


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Splits text into one-sentence chunks, each carrying a pause to insert after it.

    Sentence-level (rather than char-bounded-group) chunking is what lets us
    insert an explicit pause after every sentence and a longer one after every
    paragraph — without it XTTS reads straight through with no breathing
    room, which comes out rushed and unnatural.
    """
    paragraphs = [p.strip() for p in _PARAGRAPH_RE.split(text) if p.strip()]
    chunks: list[Chunk] = []
    for para in paragraphs:
        sentences = [s.text.strip() for s in sentenize(para) if s.text.strip()]
        for i, sentence in enumerate(sentences):
            pieces = _hard_wrap(sentence, max_chars) if len(sentence) > max_chars else [sentence]
            is_last_sentence = i == len(sentences) - 1
            for j, piece in enumerate(pieces):
                is_last_piece = j == len(pieces) - 1
                if not is_last_piece:
                    pause = 0
                elif is_last_sentence:
                    pause = PARAGRAPH_PAUSE_MS
                else:
                    pause = SENTENCE_PAUSE_MS
                chunks.append(Chunk(text=piece, pause_after_ms=pause))
    if chunks:
        chunks[-1].pause_after_ms = 0
    return chunks
