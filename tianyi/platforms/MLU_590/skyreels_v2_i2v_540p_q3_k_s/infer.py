"""Animate an image with SkyReels-V2 I2V 14B Q3_K_S on MLU590."""

from fractions import Fraction

import av
import numpy as np
from PIL import Image, ImageSequence

from tianyi.platforms.MLU_590.wan_gguf import run_i2v


def encode(files, output):
    with (
        Image.open(files[0]) as clip,
        av.open(
            str(output), "w", format="mp4", options={"movflags": "+faststart"}
        ) as video,
    ):
        stream = video.add_stream("libx264", rate=24)
        stream.width, stream.height = clip.size
        stream.pix_fmt = "yuv420p"
        stream.codec_context.options = {"preset": "fast", "crf": "18"}
        for index, image in enumerate(ImageSequence.Iterator(clip)):
            frame = av.VideoFrame.from_ndarray(
                np.asarray(image.convert("RGB")), format="rgb24"
            )
            frame.pts = index
            frame.time_base = Fraction(1, 24)
            video.mux(stream.encode(frame))
        video.mux(stream.encode())


if __name__ == "__main__":
    run_i2v(
        "skyreels_v2_i2v_540p_q3_k_s",
        __doc__,
        server_module="tianyi.platforms.MLU_590.skyreels_v2_i2v_540p_q3_k_s.server",
        image_node="11",
        prompt_node="4",
        copy_input=True,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=encode,
    )
