import subprocess
from pathlib import Path


def denoise(input_path: Path, output_path: Path) -> None:
    """Removes steady-state mic hiss/hum from a voice reference clip.

    Cloning quality is very sensitive to reference cleanliness — noise in
    the reference bleeds straight into the cloned voice's timbre. `afftdn`
    (FFT-based adaptive denoiser) needs no external model file, unlike
    `arnndn`, so it's the simplest thing that helps.
    """
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(input_path),
            "-af", "afftdn=nr=8:nf=-30",
            "-acodec", "pcm_s16le",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
