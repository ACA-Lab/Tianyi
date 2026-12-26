"""Run HunyuanWorld-Voyager on one MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.hunyuanworld_voyager.infer import main

if __name__ == "__main__":
    torch.mlu.set_device(0)
    main(crop_encoder="/opt/tianyi/ffmpeg44/bin/ffmpeg")
