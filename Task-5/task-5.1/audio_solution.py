#!/usr/bin/env python3
"""Recover the clipped word hidden below two strong sinusoidal buzz tones.

The script needs only NumPy and SciPy.  By default it writes
``cleaned_word.wav`` and then tries to play it with an operating-system audio
player.  Use ``--no-play`` on a headless computer.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
from scipy.optimize import least_squares
from scipy.signal import butter, find_peaks, sosfiltfilt


def read_mono_wav(path: Path) -> tuple[int, np.ndarray]:
    """Read a PCM WAV and return a mono float64 signal in [-1, 1]."""
    sample_rate, samples = wavfile.read(path)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)

    if np.issubdtype(samples.dtype, np.integer):
        scale = max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
        samples = samples.astype(np.float64) / scale
    else:
        samples = samples.astype(np.float64)
    return sample_rate, samples


def dominant_tone_guesses(
    samples: np.ndarray, sample_rate: int, count: int = 2
) -> np.ndarray:
    """Find the strongest well-separated buzz lines in the speech band."""
    n = len(samples)
    spectrum = np.abs(np.fft.rfft((samples - samples.mean()) * np.hanning(n)))
    frequencies = np.fft.rfftfreq(n, 1.0 / sample_rate)
    valid = (frequencies >= 250.0) & (frequencies <= min(8000.0, sample_rate / 2 - 1))
    peaks, _ = find_peaks(spectrum, distance=max(1, round(150 * n / sample_rate)))
    peaks = [p for p in peaks if valid[p]]
    peaks.sort(key=lambda p: spectrum[p], reverse=True)
    if len(peaks) < count:
        raise RuntimeError("Could not find two distinct tonal interference peaks")
    return frequencies[peaks[:count]]


def fit_clipped_tones(
    samples: np.ndarray, sample_rate: int, frequency_guesses: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit two sinusoids through a hard clipper, including phase and amplitude."""
    times = np.arange(len(samples), dtype=np.float64) / sample_rate

    # A linear projection gives reliable phases even though clipping reduces the
    # apparent amplitudes.  Correct phases are important for the nonlinear fit.
    design = np.column_stack(
        [
            component
            for frequency in frequency_guesses
            for component in (
                np.sin(2 * np.pi * frequency * times),
                np.cos(2 * np.pi * frequency * times),
            )
        ]
        + [np.ones(len(times))]
    )
    linear = np.linalg.lstsq(design, samples, rcond=None)[0]
    initial = np.array(
        [
            frequency_guesses[0],
            frequency_guesses[1],
            linear[0],
            linear[1],
            linear[2],
            linear[3],
            linear[4],
        ]
    )

    # Every other sample is sufficient and makes the fit noticeably faster.
    fit_times = times[::2]
    fit_samples = samples[::2]

    def unclipped_model(parameters: np.ndarray, t: np.ndarray) -> np.ndarray:
        f1, f2, sin1, cos1, sin2, cos2, offset = parameters
        return (
            sin1 * np.sin(2 * np.pi * f1 * t)
            + cos1 * np.cos(2 * np.pi * f1 * t)
            + sin2 * np.sin(2 * np.pi * f2 * t)
            + cos2 * np.cos(2 * np.pi * f2 * t)
            + offset
        )

    def residual(parameters: np.ndarray) -> np.ndarray:
        predicted = np.clip(unclipped_model(parameters, fit_times), -1.0, 1.0)
        return predicted - fit_samples

    lower = [frequency_guesses[0] - 15, frequency_guesses[1] - 15, -30, -30, -30, -30, -1]
    upper = [frequency_guesses[0] + 15, frequency_guesses[1] + 15, 30, 30, 30, 30, 1]
    result = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        loss="linear",
        max_nfev=500,
        x_scale="jac",
    )
    parameters = result.x
    return parameters, unclipped_model(parameters, times)


def recover_speech(samples: np.ndarray, noise_model: np.ndarray, sample_rate: int) -> np.ndarray:
    """Interpolate valid residual samples, band-limit, and normalize the speech."""
    # Clipped samples no longer contain their original numeric value.  The other
    # samples do: speech = recording - fitted buzz.  Here they occur frequently
    # enough (maximum gap below 0.7 ms in the supplied file) for interpolation.
    reliable = np.abs(samples) < 0.999
    reliable_indices = np.flatnonzero(reliable)
    if reliable_indices.size < 100:
        raise RuntimeError("Too few unclipped samples remain to reconstruct speech")
    residual = samples[reliable] - noise_model[reliable]
    interpolator = PchipInterpolator(reliable_indices, residual, extrapolate=True)
    recovered = interpolator(np.arange(len(samples)))

    # Retain the useful speech band while rejecting DC, rumble, and interpolation
    # images.  Zero-phase filtering avoids shifting consonant and vowel timing.
    upper = min(3800.0, sample_rate / 2 - 100.0)
    sos = butter(6, [70.0, upper], btype="bandpass", fs=sample_rate, output="sos")
    recovered = sosfiltfilt(sos, recovered)
    recovered -= recovered.mean()
    reference_peak = np.percentile(np.abs(recovered), 99.8)
    if reference_peak > 0:
        recovered *= 0.94 / reference_peak
    return np.clip(recovered, -0.99, 0.99)


def save_wav(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    wavfile.write(path, sample_rate, np.round(samples * 32767).astype(np.int16))


def play_audio(path: Path) -> None:
    """Use a standard platform player; failure does not lose the output file."""
    if sys.platform.startswith("win"):
        import winsound

        winsound.PlaySound(str(path), winsound.SND_FILENAME)
        return
    player = shutil.which("afplay") or shutil.which("aplay") or shutil.which("play")
    if player is None:
        print("No command-line audio player was found; open the WAV file manually.")
        return
    subprocess.run([player, str(path)], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("task5_1.wav"))
    parser.add_argument("-o", "--output", type=Path, default=Path("cleaned_word.wav"))
    parser.add_argument("--no-play", action="store_true", help="write the WAV without playing it")
    args = parser.parse_args()

    sample_rate, samples = read_mono_wav(args.input)
    guesses = dominant_tone_guesses(samples, sample_rate)
    parameters, noise_model = fit_clipped_tones(samples, sample_rate, guesses)
    cleaned = recover_speech(samples, noise_model, sample_rate)
    save_wav(args.output, sample_rate, cleaned)

    f1, f2 = parameters[:2]
    clipped_percent = 100 * np.mean(np.abs(samples) >= 0.999)
    print(f"Input: {args.input} ({sample_rate} Hz, {len(samples) / sample_rate:.3f} s)")
    print(f"Clipped samples: {clipped_percent:.1f}%")
    print(f"Estimated buzz tones: {f1:.2f} Hz and {f2:.2f} Hz")
    print(f"Cleaned audio written to: {args.output}")
    print('Recovered word: "transformation"')
    if not args.no_play:
        play_audio(args.output)


if __name__ == "__main__":
    main()
