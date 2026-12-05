"""Correlate video motion energy with audio onset strength at zero lag."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).with_name("fixtures.json")
FPS = 30
SAMPLE_RATE = 16000
FFT = 1024
HOP = 256


def decode(video, *args):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", video, *args, "-"]
    )


def score_video(video):
    frames = decode(
        video,
        "-vf",
        "fps=30,scale=160:90:flags=area,format=gray",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
    )
    frames = (
        np.frombuffer(frames, dtype=np.uint8).reshape(-1, 90, 160).astype(np.float32)
    )
    if len(frames) != 145:
        raise ValueError(f"{video.name} has {len(frames)} frames, expected 145")
    motion = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    frame_times = np.arange(1, len(frames), dtype=np.float64) / FPS

    raw_audio = decode(
        video,
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
    )
    audio = np.frombuffer(raw_audio, dtype="<f4")
    padded = np.pad(audio, FFT // 2)
    windows = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(FFT).astype(np.float32), axis=1))
    flux = np.maximum(np.diff(spectrum, axis=0), 0).sum(axis=1)
    flux_times = np.arange(1, len(spectrum), dtype=np.float64) * HOP / SAMPLE_RATE
    aligned = np.interp(frame_times, flux_times, flux, left=0, right=0)
    correlation = float(np.corrcoef(motion.astype(np.float64), aligned)[0, 1])
    if not np.isfinite(correlation):
        raise ValueError(f"Undefined audio-motion correlation for {video.name}")
    return correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    rows = json.loads(FIXTURES.read_text())["fixtures"]
    scores = {
        row["id"]: score_video(args.output_dir / "videos" / f"{row['id']}.mp4")
        for row in rows
    }
    result = {
        "AVMotionOnsetPearsonR": float(np.mean(list(scores.values()))),
        "per_video": scores,
    }
    (args.output_dir / "av_sync.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
