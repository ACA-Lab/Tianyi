"""Generate a video with LTX-2.3 Pixar Toon on MetaX C500."""

import shutil
from fractions import Fraction
from pathlib import Path

import av

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_pixar_toon"


def save_video(files, output):
    """Restore the 24 fps timeline without re-encoding the video or audio."""
    with av.open(str(files[0])) as source:
        video = source.streams.video[0]
        if video.average_rate == 24:
            shutil.copyfile(files[0], output)
            return
        # Match the rounded time base of ComfyUI's 17-frame MP4.
        timing = video.base_rate, video.average_rate, video.time_base
        if timing != (24, Fraction(8500, 353), Fraction(1, 16000)):
            raise ValueError(f"Unexpected video timing at {video.average_rate} fps")

        with av.open(
            str(output), "w", options={"video_track_timescale": "24000"}
        ) as dest:
            streams = [dest.add_stream_from_template(s) for s in source.streams]
            streams[video.index].time_base = Fraction(1, 24)
            for packet in source.demux():
                if packet.dts is None:
                    continue
                if packet.stream.type == "video":
                    scale = packet.time_base * 24
                    packet.pts = round(packet.pts * scale)
                    packet.dts = round(packet.dts * scale)
                    packet.duration = 1
                    packet.time_base = Fraction(1, 24)
                packet.stream = streams[packet.stream.index]
                dest.mux(packet)


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        encode=save_video,
        extra_server_args=(
            "--disable-cuda-malloc",
            "--async-offload",
            "2",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
