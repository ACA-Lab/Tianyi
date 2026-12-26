"""Trim SAT outputs with the FFmpeg binary used by the MLU590 run."""

from imageio_ffmpeg import get_ffmpeg_exe

from ._clip import main

if __name__ == "__main__":
    main(get_ffmpeg_exe(), "/opt/tianyi/ffmpeg44/bin/ffprobe")
