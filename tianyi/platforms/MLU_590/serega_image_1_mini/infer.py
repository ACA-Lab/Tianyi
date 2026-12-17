"""Generate Serega portraits in FP32 on MLU590."""

import torch

from tianyi.models.serega_image_1_mini.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(2)
    set_precision()
    main(device="mlu")
