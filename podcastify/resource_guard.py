"""Keeps the pipeline from starving the desktop of CPU/GPU while it runs.

RLIMIT_AS is deliberately NOT used here: CUDA reserves a huge virtual address
space on init regardless of actual usage, so a hard address-space limit
reliably breaks `torch.cuda` before it breaks anything we actually care about.
"""

import os

import torch


def apply_limits(cpu_threads: int, gpu_memory_fraction: float, device: str) -> None:
    torch.set_num_threads(cpu_threads)
    os.nice(10)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction, 0)


def default_cpu_threads() -> int:
    total = os.cpu_count() or 4
    return max(1, total - 4)
