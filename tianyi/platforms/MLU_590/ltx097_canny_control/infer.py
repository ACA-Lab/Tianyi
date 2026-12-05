"""Generate video with LTX 0.9.7 IC-LoRA and static Canny control on MLU590."""

import os
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltx_iclora_control import crop_reference, run_control_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_canny_clips(requests, folder, _config):
    controls = []
    for index, request in enumerate(requests):
        image = crop_reference(request["image"])
        reference = folder / f"reference-{index:03d}.jpg"
        image.save(reference, quality=95)
        clip = reference.with_suffix(".mp4")
        pixels = np.asarray(image)
        with av.open(str(clip), mode="w") as container:
            stream = container.add_stream("libx264", rate=24)
            stream.width, stream.height = image.size
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "veryfast"}
            for pts in range(17):
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = pts
                frame.time_base = Fraction(1, 24)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        controls.append((reference, clip))
    return controls


def prepare_server(work, config):
    headless_server(work, config)
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_control_workflow(
        models / "ltx097_canny_control",
        __doc__,
        prepare_canny_clips,
        prepare_server=prepare_server,
    )
