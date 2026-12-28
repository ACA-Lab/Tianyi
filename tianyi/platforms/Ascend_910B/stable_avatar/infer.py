"""Animate a portrait from speech with StableAvatar on one Ascend 910B."""

import torch
from wan.utils.fp8_optimization import replace_parameters_by_name

from tianyi.models.stable_avatar.infer import load_pipeline, main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_npu_pipeline(checkpoint, config):
    pipe = load_pipeline(checkpoint, config)
    transformer = pipe.transformer
    replace_parameters_by_name(transformer, ["modulation"], device="npu:0")
    transformer.freqs = torch.view_as_real(transformer.freqs).float().to("npu:0")
    return pipe.to(device="npu:0")


if __name__ == "__main__":
    use_fp32()
    main(loader=load_npu_pipeline, device="cpu")
