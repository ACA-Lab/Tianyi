"""Run UniPic-2 Kontext on Ascend 910B."""

from unittest.mock import patch

import torch
from unipicv2 import pipeline_stable_diffusion_3_kontext as kontext

from tianyi.models.unipic2_kontext import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    # Match the initial latent while leaving VAE posterior sampling on the NPU.
    with patch.object(kontext, "randn_tensor", sfu_noise):
        infer.main(device="npu:0", device_map=None, generator_device="cpu")
