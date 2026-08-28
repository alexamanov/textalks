from pathlib import Path

import pymupdf4llm

SUPPORTED_SUFFIXES = {".txt", ".pdf"}


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return pymupdf4llm.to_markdown(str(path))
    raise ValueError(f"Unsupported input format: {suffix} (supported: {sorted(SUPPORTED_SUFFIXES)})")
