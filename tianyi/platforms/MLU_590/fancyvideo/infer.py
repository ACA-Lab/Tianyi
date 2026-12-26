"""Generate text-to-video clips with FancyVideo on MLU590."""

import cv2

from tianyi.models.fancyvideo.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

from .compat import install, patch_peft_conv2d


def encode_video(path, frames, fps):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV mp4v encoder is unavailable")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


if __name__ == "__main__":
    set_precision()
    install()
    patch_peft_conv2d()
    main(encode=encode_video)
