"""Generate IMM images on Ascend 910B and score pool3 features on CPU."""

import torch

from evaluation.imm_imagenetv2.evaluate import main
from tianyi.platforms.Ascend_910B.luma_imm.infer import generate, load_model

if __name__ == "__main__":
    torch.set_num_threads(8)
    main(load_model, generate, device="cpu")
