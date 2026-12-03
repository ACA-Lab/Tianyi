"""Encode the 100 grayscale DAVIS validation windows used by the benchmark."""

import io
import json
import wave
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from evaluation.davis_video_restoration.data import ffmpeg
from evaluation.davis_video_vae.data import validation_archive

FRAME_COUNT = 17


def windows():
    return json.loads(Path(__file__).with_name("windows.json").read_text())


def frame_paths(window):
    sequence, start = window
    return [
        f"DAVIS/JPEGImages/480p/{sequence}/{start + frame:05d}.jpg"
        for frame in range(FRAME_COUNT)
    ]


def silent_track(path):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(48000)
        audio.writeframes(bytes(48000 * 2 * 2))


def encode_window(archive, window, folder, audio):
    folder.mkdir(parents=True, exist_ok=True)
    for index, member in enumerate(frame_paths(window)):
        with Image.open(io.BytesIO(archive.read(member))) as image:
            image.convert("RGB").convert("L").convert("RGB").save(
                folder / f"frame{index:02d}.png"
            )
    video = folder / "gray.mp4"
    ffmpeg(
        "-threads",
        1,
        "-framerate",
        24,
        "-start_number",
        0,
        "-i",
        folder / "frame%02d.png",
        "-i",
        audio,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        18,
        "-pix_fmt",
        "yuv420p",
        "-threads:v",
        15,
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        video,
    )
    return video, folder / "frame00.png"


def prepare(output):
    audio = output / "silent.wav"
    silent_track(audio)
    with (
        ZipFile(validation_archive()) as archive,
        (output / "requests.jsonl").open("w") as stream,
    ):
        for index, window in enumerate(windows()):
            video, first_frame = encode_window(
                archive, window, output / "input" / f"{index:03d}", audio
            )
            request = {
                "video": str(video),
                "first_frame": str(first_frame),
                "seed": 42 + index,
                "output": str(output / "predictions" / f"sample_{index:03d}.mp4"),
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(Path("/outputs"))
