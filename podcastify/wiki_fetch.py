"""Fetches plain-text extracts (optionally one named section) from Wikipedia.

Used to ground LLM retellings in real facts for sub-topics a primary source
doesn't cover in enough depth on its own -- e.g. a person's biography article
lists film titles/years/co-stars without plots. Built after Qwen invented
wrong character names, directors, and co-stars when asked to describe film
plots from a source that didn't actually contain them (Audrey Hepburn
filmography retelling, 2026-08-19) -- the fix is to fetch each film's own
article and hand the LLM its real "Сюжет" section, not to trust the model to
know (or admit not knowing) the plot on its own.

No third-party HTTP dependency -- stdlib `urllib` is enough for the plain
Wikipedia REST/action API.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "podcastify-research/1.0 (personal local project)"

# ru.wikipedia.org rate-limited us even with a 1s gap between requests during
# development (2026-08-19) -- widen the gap and back off with retries on 429
# rather than just failing the batch.
_MIN_INTERVAL_SEC = 2.5
_last_request_time = 0.0


def _get_json(url: str, max_retries: int = 4) -> dict:
    global _last_request_time
    for attempt in range(max_retries):
        wait = _MIN_INTERVAL_SEC - (time.monotonic() - _last_request_time)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.load(resp)
            _last_request_time = time.monotonic()
            return data
        except urllib.error.HTTPError as e:
            _last_request_time = time.monotonic()
            if e.code == 429 and attempt < max_retries - 1:
                backoff = float(e.headers.get("Retry-After", 5 * (attempt + 1)))
                time.sleep(backoff)
                continue
            raise
    raise RuntimeError("unreachable")


def search_title(query: str, lang: str = "ru") -> str | None:
    """Resolves a rough query (e.g. "Сабрина фильм 1954") to the closest
    real article title, since Wikipedia titles often carry disambiguation
    suffixes ("(фильм, 1954)") that are impractical to guess exactly."""
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={urllib.parse.quote(query)}&format=json&srlimit=1"
    )
    results = _get_json(url).get("query", {}).get("search", [])
    return results[0]["title"] if results else None


def fetch_extract(title: str, lang: str = "ru") -> str:
    """Plain-text extract of a Wikipedia article, all sections included with
    '== Heading ==' markers kept (so callers can slice a section out
    afterward)."""
    url = (
        f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts"
        f"&explaintext=1&titles={urllib.parse.quote(title)}&format=json"
    )
    pages = _get_json(url).get("query", {}).get("pages", {})
    for page in pages.values():
        return page.get("extract", "")
    return ""


def extract_section(full_text: str, heading: str) -> str | None:
    """Deterministically slices out one '== heading ==' section (up to the
    next heading at any level), returning None if not present. Structure
    extraction stays regex, never left to an LLM to locate -- same principle
    already applied to Article/Section parsing in the translate pipeline
    (see wiki/translate-pipeline.md)."""
    pattern = re.compile(rf"^={{1,4}}\s*{re.escape(heading)}\s*={{1,4}}\s*$", re.MULTILINE)
    match = pattern.search(full_text)
    if not match:
        return None
    start = match.end()
    next_heading = re.search(r"^={1,4}\s*\S", full_text[start:], re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(full_text)
    return full_text[start:end].strip()


def fetch_section(query: str, heading: str, lang: str = "ru") -> tuple[str, str] | None:
    """Convenience: resolve title -> fetch extract -> slice one section.
    Returns (resolved_title, section_text), or None if the title couldn't be
    resolved or the section isn't present on that page."""
    title = search_title(query, lang=lang)
    if not title:
        return None
    full_text = fetch_extract(title, lang=lang)
    section = extract_section(full_text, heading)
    if section is None:
        return None
    return title, section
