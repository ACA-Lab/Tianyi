"""Generate Pulse2Pulse waveforms on Ascend 910B."""

import numpy as np
import torch

from tianyi.models.deepfake_ecg.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_pair


def sample_noise(seed):
    torch.manual_seed(seed)
    words, _ = philox_pair(seed, 8 * 5000)
    uniform = words * np.float32(2**-32) + np.float32(2**-33)
    values = 2 * uniform - 1
    # CUDA uniform_ maps the rounded upper endpoint back to the lower one.
    values[values == 1] = -1
    return torch.from_numpy(values.reshape(1, 8, 5000)).to("npu:0")


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", noise_fn=sample_noise)
