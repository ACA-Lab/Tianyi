"""Generate Pulse2Pulse ECG waveforms on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.deepfake_ecg.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0", torch.mlu.manual_seed_all)
