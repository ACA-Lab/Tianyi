import json
import subprocess

import imageio_ffmpeg
import numpy as np


def center_crop(image, width, height, upscale_method, **kwargs):
    from comfy.utils import common_upscale

    _, h, w, _ = image.shape
    aspect = width / height
    if w / h > aspect:
        size = round(h * aspect)
        image = image.narrow(2, (w - size) // 2, size)
    else:
        size = round(w / aspect)
        image = image.narrow(1, (h - size) // 2, size)
    resized = common_upscale(
        image.cpu().movedim(-1, 1), width, height, upscale_method, crop="disabled"
    )
    return (resized.movedim(1, -1),)


def resize_long_edge(images, longer_edge):
    from comfy_extras.nodes_dataset import ResizeImagesByLongerEdgeNode

    return (ResizeImagesByLongerEdgeNode._process(images, longer_edge),)


def frame_count(expression, **inputs):
    value = inputs["variables.a"]
    if expression == "1+ 8*(round(a*b)/8)":
        value = 1 + round(value * inputs["variables.b"])
    elif expression != "a":
        raise ValueError(expression)
    return float(value), int(value)


def save_silent_video(
    images, output, frame_rate, *, pix_fmt="yuv420p", crf=19, prompt=None
):
    _, height, width, _ = images.shape
    rgb = np.clip(images.cpu().numpy() * 255 + 0.5, 0, 255).astype(np.uint8)
    options = (
        "-v error -f rawvideo -pix_fmt rgb24 -color_range pc -colorspace rgb "
        f"-color_primaries bt709 -color_trc bt709 -s {width}x{height} -r {frame_rate} "
        f"-i - -y -c:v libx264 -pix_fmt {pix_fmt} -crf {crf} -vf scale=out_color_matrix=bt709 "
        "-color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709"
    )
    command = [imageio_ffmpeg.get_ffmpeg_exe(), *options.split()]
    if prompt is not None:
        command.extend(
            [
                "-metadata",
                "prompt=" + json.dumps(prompt),
                "-movflags",
                "use_metadata_tags",
            ]
        )
    subprocess.run(
        [*command, output],
        input=rgb.tobytes(),
        check=True,
    )


HANDLERS = {
    "ImageResizeKJv2": center_crop,
    "INTConstant": lambda value: (value,),
    "SimpleCalculatorKJ": frame_count,
    "ResizeImagesByLongerEdge": resize_long_edge,
}
