"""Restore each clip with the A100 sequence of per-frame latent draws."""

from unittest.mock import patch

from pipeline import stream_diffvsr_pipeline

from tianyi.models.stream_diffvsr.infer import main, restore_sequence
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def restore(model, flow, sequence, output, seed, sampling):
    noise = PhiloxNoise(seed)

    def draw(shape, *, generator, device, dtype):
        return noise(shape, device=device, dtype=dtype)

    with patch.object(stream_diffvsr_pipeline, "randn_tensor", draw):
        restore_sequence(model, flow, sequence, output, seed, sampling)


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", restore=restore)
