"""Generate video and audio with the distilled daVinci-MagiHuman FP8 model on C500."""

import os


def main():
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["CPU_OFFLOAD"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from tianyi.models.davinci_magihuman_fp8 import infer

    infer.main()


if __name__ == "__main__":
    main()
