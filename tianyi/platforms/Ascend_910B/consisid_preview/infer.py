"""Generate a reference-conditioned video with ConsisID on Ascend 910B."""

import math
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.consisid import pipeline_consisid
from diffusers.schedulers import scheduling_dpm_cogvideox
from facexlib.parsing import ParseNet
from facexlib.utils import face_restoration_helper
from insightface.model_zoo import model_zoo
from insightface.model_zoo.model_zoo import PickableInferenceSession

from tianyi.models.consisid_preview import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def cpu_session(path, **kwargs):
    kwargs["providers"] = ["CPUExecutionProvider"]
    return PickableInferenceSession(path, **kwargs)


def init_parsenet(**kwargs):
    # ConsisID immediately replaces ParseNet with BiSeNet. Keep its RNG draws.
    ParseNet(in_size=512, out_size=512, parsing_ch=19)


def generate(reference, prompt, seed, output):
    counter = 0

    def draw(shape, **options):
        nonlocal counter
        # The VAE, initial latents and DPM steps share one Philox stream.
        noise = sfu_noise(shape, counter=counter, **options)
        counter += math.ceil(noise.numel() / (4 * 108 * 2048))
        return noise

    with (
        patch.object(model_zoo, "PickableInferenceSession", cpu_session),
        patch.object(face_restoration_helper, "init_parsing_model", init_parsenet),
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline_consisid, "randn_tensor", draw),
        patch.object(scheduling_dpm_cogvideox, "randn_tensor", draw),
    ):
        infer.generate(
            reference, prompt, seed, output, device="npu:0", generator_device="cpu"
        )


if __name__ == "__main__":
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    infer.main(run=generate)
