"""Animate an RGB reference image with SparseCtrl on MetaX C500."""

from pathlib import Path

from tianyi.models.animatediff_sparsectrl_rgb import infer
from tianyi.models.ltxv_webp import encode_rgb_h264


def save_video(frames, output, fps):
    encode_rgb_h264(
        frames,
        frames[0].size,
        output,
        fps=fps,
        crf=23,
        faststart=True,
        ffmpeg="/usr/bin/ffmpeg",
    )


if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video,
        image_conditioned=True,
        prepare_condition=infer.conditioning_frames,
    )
