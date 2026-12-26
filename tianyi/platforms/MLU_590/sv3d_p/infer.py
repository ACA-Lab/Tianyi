"""Generate an orbital video with SV3D_p on MLU590."""

import torch

from tianyi.models.sv3d_p.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    torch.backends.mlu.custom.allow_tf32 = True
    main(device="mlu:0")
