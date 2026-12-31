from unittest.mock import patch

import numpy as np
import torch

from tianyi.models.ltx2_pose_control.infer import guide_batch, parse_request
from tianyi.platforms.Ascend_910B.comfy_ltx import main
from tianyi.platforms.Ascend_910B.comfy_quantization import rounding_bytes


def write_poses(directory, graph, request):
    canvas = graph["8"]["inputs"]
    guides = guide_batch(
        request["guide_dir"], canvas["length"], (canvas["width"], canvas["height"])
    )
    np.save(directory / graph["24"]["inputs"]["file"], guides)


def run():
    request = parse_request()
    import comfy.float as rounding

    original = rounding.stochastic_rounding

    def round_weight(value, dtype, seed=0):
        if value.device.type == "npu" and dtype in (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ):
            # Each LoRA weight has its own seed, independent of the video noise.
            rng = rounding_bytes(seed, value.shape).to(value.device)
            return rounding._ck_stochastic_rounding_fp8(value, rng, dtype)
        return original(value, dtype, seed)

    with patch.object(rounding, "stochastic_rounding", round_weight):
        main(
            "ltx2_pose_control",
            requests=[vars(request)],
            prepare_input=write_poses,
            native_noise=True,
        )


if __name__ == "__main__":
    run()
