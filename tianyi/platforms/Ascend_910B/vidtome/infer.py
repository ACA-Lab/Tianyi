"""Edit a short clip with VidToMe on Ascend."""

from functools import partial

import torch

from tianyi.models.vidtome import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

clip_checkpoint = infer.clip_checkpoint
edit = partial(infer.edit, device="npu")


def load_model():
    torch.set_num_threads(4)
    use_fp32()
    return infer.load_model(device="npu:0")


if __name__ == "__main__":
    infer.main(load=load_model, edit_video=edit)
