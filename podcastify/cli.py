import tempfile
from pathlib import Path
from typing import Optional

import typer

from . import assemble, denoise, ingest, normalize, qc, resource_guard, stress_fix, tts

app = typer.Typer()


@app.command()
def convert(
    input_path: Path = typer.Argument(..., exists=True, help="Input .txt or .pdf file"),
    output_path: Path = typer.Option(Path("output.mp3"), "--output", "-o"),
    speaker_wav: Optional[Path] = typer.Option(None, "--speaker-wav", help="Reference clip to clone a voice from"),
    speaker: Optional[str] = typer.Option(None, "--speaker", help="Built-in XTTS preset name"),
    speed: float = typer.Option(1.0, "--speed", help="1.0 = model default pace; lower is slower"),
    temperature: float = typer.Option(0.65, "--temperature", help="Lower = more stable/less varied articulation"),
    repetition_penalty: float = typer.Option(2.0, "--repetition-penalty"),
    denoise_reference: bool = typer.Option(False, "--denoise-reference/--no-denoise-reference"),
    verify_chunks: bool = typer.Option(
        False, "--verify-chunks/--no-verify-chunks",
        help="Re-transcribe each synthesized chunk with Whisper: trim hallucinated trailing words, "
        "shrink unnaturally long internal gaps between words, and check/retry mis-stressed words "
        "(falling back to DSP reshaping if retries don't fix it). Slower.",
    ),
    stress_fix_retries: int = typer.Option(
        stress_fix.DEFAULT_STRESS_FIX_RETRIES, "--stress-fix-retries",
        help="With --verify-chunks: how many times to regenerate a chunk with a detected stress "
        "mismatch before falling back to DSP reshaping.",
    ),
    qc_report: bool = typer.Option(
        False, "--qc-report/--no-qc-report",
        help="After assembly, scan the final audio (Silero VAD pause/silence structure + whole-file "
        "Whisper transcript diff) and print a list of likely problem timestamps to spot-check, "
        "instead of listening to the whole file blind. Not a substitute for listening.",
    ),
    device: str = typer.Option("auto", "--device", help="auto | cuda | cpu"),
    cpu_threads: int = typer.Option(resource_guard.default_cpu_threads(), "--cpu-threads"),
    gpu_memory_fraction: float = typer.Option(0.7, "--gpu-memory-fraction"),
) -> None:
    resolved_device = device if device != "auto" else ("cuda" if _cuda_available() else "cpu")
    resource_guard.apply_limits(cpu_threads, gpu_memory_fraction, resolved_device)

    typer.echo(f"Loading text from {input_path}...")
    text = ingest.load_text(input_path)
    text = normalize.strip_markdown(text)
    text = normalize.expand_acronyms(text)
    text = normalize.normalize_numbers(text)
    chunks = normalize.split_into_chunks(text)
    typer.echo(f"{len(chunks)} chunks to synthesize on {resolved_device} ({cpu_threads} CPU threads).")

    with tempfile.TemporaryDirectory(prefix="podcastify_") as tmp:
        tmp_path = Path(tmp)

        resolved_speaker_wav = None
        if speaker_wav:
            resolved_speaker_wav = speaker_wav
            if denoise_reference:
                denoised = tmp_path / "reference_denoised.wav"
                denoise.denoise(speaker_wav, denoised)
                resolved_speaker_wav = denoised

        synth = tts.Synthesizer(
            device=resolved_device,
            speaker=speaker,
            speaker_wav=str(resolved_speaker_wav) if resolved_speaker_wav else None,
            speed=speed,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        typer.echo(f"Voice: {'clone from ' + str(speaker_wav) if speaker_wav else synth.speaker}")

        wav_chunks: list[tuple[Path, int]] = []
        for i, chunk in enumerate(chunks):
            out = tmp_path / f"chunk_{i:05d}.wav"
            synth.synth_chunk(chunk.text, out)
            if verify_chunks:
                stress_status = stress_fix.verify_and_fix_stress(
                    out, chunk.text,
                    lambda: synth.synth_chunk(chunk.text, out),
                    max_retries=stress_fix_retries,
                )
                if stress_status == "fixed_by_retry":
                    typer.echo(f"[{i + 1}/{len(chunks)}] stress mismatch fixed by retry")
                elif stress_status == "dsp_fallback":
                    typer.echo(f"[{i + 1}/{len(chunks)}] stress mismatch survived retries, applied DSP fallback")
                if qc.trim_hallucinated_tail(out, chunk.text):
                    typer.echo(f"[{i + 1}/{len(chunks)}] trimmed hallucinated tail")
                if qc.trim_internal_pauses(out, chunk.text):
                    typer.echo(f"[{i + 1}/{len(chunks)}] trimmed internal pause(s)")
            wav_chunks.append((out, chunk.pause_after_ms))
            typer.echo(f"[{i + 1}/{len(chunks)}] synthesized")

        typer.echo("Assembling final audio...")
        assemble.concat_and_master(wav_chunks, output_path, tmp_path)

        if qc_report:
            typer.echo("Running QC scan...")
            full_expected_text = " ".join(chunk.text for chunk in chunks)
            expected_pauses_ms = [pause_ms for _, pause_ms in wav_chunks]
            issues = qc.scan_final_audio(output_path, full_expected_text, expected_pauses_ms)
            typer.echo(qc.format_qc_report(issues))

    typer.echo(f"Done: {output_path}")


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


if __name__ == "__main__":
    app()
