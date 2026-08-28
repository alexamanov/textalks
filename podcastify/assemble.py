import subprocess
from pathlib import Path

SAMPLE_RATE = 24000  # must match Synthesizer's model output rate


ROOM_TONE_AMPLITUDE = 0.006


def _make_silence(duration_ms: int, out_path: Path, amplitude: float = ROOM_TONE_AMPLITUDE) -> None:
    """Generates a pause clip — very quiet pink noise (room tone), not true digital
    silence, so gaps between phrases don't read as an inhuman, dead-air "chasm".
    Faded in/out at the edges to avoid audible clicks where it meets speech.
    """
    duration_s = duration_ms / 1000
    fade_d = min(0.03, duration_s / 2)
    fade_out_start = max(0.0, duration_s - fade_d)
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"anoisesrc=color=pink:amplitude={amplitude}:sample_rate={SAMPLE_RATE}",
            "-t", f"{duration_s:.3f}",
            "-af", f"afade=t=in:d={fade_d:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade_d:.3f}",
            "-ac", "1", "-acodec", "pcm_s16le", str(out_path),
        ],
        check=True,
        capture_output=True,
    )


def concat_and_master(
    chunks: list[tuple[Path, int]], output_path: Path, tmp_dir: Path, room_tone_amplitude: float = ROOM_TONE_AMPLITUDE
) -> None:
    """Concatenates chunk wavs — with a pause after each — and masters loudness.

    `chunks` is (wav_path, pause_after_ms) pairs; a silence clip of that
    duration is inserted after the corresponding chunk so sentence/paragraph
    boundaries get real breathing room instead of running straight together.

    All done via ffmpeg subprocesses, not pydub/pyloudnorm, to avoid loading
    the full audio into a Python array — irrelevant for a short clip but real
    memory pressure for a multi-hour book. Intermediate files live in
    `tmp_dir`, which the caller is expected to clean up (e.g. a
    TemporaryDirectory context).
    """
    list_file = tmp_dir / "concat.txt"
    raw_concat = tmp_dir / "raw.wav"
    silence_cache: dict[int, Path] = {}

    with list_file.open("w", encoding="utf-8") as f:
        for wav_path, pause_after_ms in chunks:
            f.write(f"file '{wav_path.resolve()}'\n")
            if pause_after_ms > 0:
                if pause_after_ms not in silence_cache:
                    silence_path = tmp_dir / f"silence_{pause_after_ms}ms.wav"
                    _make_silence(pause_after_ms, silence_path, amplitude=room_tone_amplitude)
                    silence_cache[pause_after_ms] = silence_path
                f.write(f"file '{silence_cache[pause_after_ms].resolve()}'\n")

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(raw_concat)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_concat),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-codec:a", "libmp3lame", "-b:a", "128k",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
