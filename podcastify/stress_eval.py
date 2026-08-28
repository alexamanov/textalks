"""Aggregate stress-placement accuracy over a batch of synthesized clips.

Wraps `stress_fix.find_mismatched_words()` (unmodified detection logic) over
a JSONL manifest produced by `external/xtts_lora_finetune/eval_stressmark_batch.py`,
grouping results per LoRA adapter — the same shape of number as round 2's
manual "27/39 (69%)" tally, but measured automatically and comparably across
adapters/rounds.

This is a LOWER-BOUND estimate of accuracy by construction, inherited from
`find_mismatched_words`: it skips single-syllable words, words ASR didn't
transcribe cleanly, and low-confidence energy reads (see stress_fix.py).
A high score here is reassuring; a middling one is not proof of failure —
spot-check the flagged clips by ear before treating this as final.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import stress_fix


@dataclass
class AdapterReport:
    adapter: str
    total_checked: int = 0
    total_mismatched: int = 0
    flagged_words: list[tuple[str, str, str]] = field(default_factory=list)  # (wav_path, word, marked_word)

    @property
    def accuracy(self) -> float | None:
        if self.total_checked == 0:
            return None
        return 1 - self.total_mismatched / self.total_checked


def score_manifest(manifest_path: Path) -> dict[str, AdapterReport]:
    reports: dict[str, AdapterReport] = {}

    with open(manifest_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    for row in rows:
        adapter = row["adapter"]
        report = reports.setdefault(adapter, AdapterReport(adapter=adapter))
        result = stress_fix.find_mismatched_words(Path(row["wav_path"]), row["plain_text"])
        report.total_checked += result.checked_count
        report.total_mismatched += len(result.mismatches)
        for m in result.mismatches:
            report.flagged_words.append((row["wav_path"], m.word, m.marked_word))

    return reports


def print_report(reports: dict[str, AdapterReport]) -> None:
    print(
        "Lower-bound accuracy estimate (skips single-syllable/ASR-unmatched/"
        "low-confidence words) — spot-check by ear before treating as final.\n"
    )
    for adapter, report in reports.items():
        acc = report.accuracy
        acc_str = f"{acc:.0%}" if acc is not None else "n/a (nothing checkable)"
        print(f"{adapter}: {report.total_checked - report.total_mismatched}/{report.total_checked} ({acc_str})")
        for wav_path, word, marked_word in report.flagged_words:
            print(f"    mis-stressed: {word!r} (expected {marked_word!r}) in {wav_path}")


if __name__ == "__main__":
    import sys

    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples/eval_stressmark_v2/manifest.jsonl")
    print_report(score_manifest(manifest))
