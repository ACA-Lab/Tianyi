"""Animate a portrait from Mandarin speech with JoyHallo-v1 on MetaX C500."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joyhallo_inference as native
import numpy as np
from moviepy.audio.io.ffmpeg_audiowriter import ffmpeg_audiowrite
from moviepy.editor import AudioFileClip, VideoClip
from moviepy.video.io.ffmpeg_writer import ffmpeg_write_video

from tianyi.models.joyhallo_v1 import infer


def write_video(tensor, output_video_file, audio_source, fps=25):
    frames = tensor.permute(1, 2, 3, 0).cpu().numpy()
    frames = np.clip(frames * 255, 0, 255).astype(np.uint8)

    def frame_at(time):
        return frames[min(int(time * fps), len(frames) - 1)]

    # Call the same MoviePy writers directly to carry the author's explicit fps.
    duration = len(frames) / fps
    with (
        TemporaryDirectory(dir=Path(output_video_file).parent) as work,
        VideoClip(frame_at, duration=duration) as clip,
    ):
        audio_path = str(Path(work) / "audio.m4a")
        clip.fps = fps
        with AudioFileClip(audio_source) as audio:
            ffmpeg_audiowrite(
                audio.subclip(0, duration), audio_path, 44100, 4, 2000, codec="aac"
            )
        ffmpeg_write_video(
            clip, str(output_video_file), fps, "libx264", audiofile=audio_path
        )


if __name__ == "__main__":
    native.tensor_to_video = write_video
    infer.main()
