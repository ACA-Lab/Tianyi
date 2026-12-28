"""Generate a 512³ O-Voxel mesh with TRELLIS.2-4B on Ascend 910B."""

import torch
from trellis2.modules.attention import config as attention
from trellis2.modules.sparse import config as sparse

from ..cpu_noise import cpu_generator
from ..device import use_fp32


def run(main):
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    torch.set_num_threads(4)
    attention.set_backend("sdpa")
    sparse.set_attn_backend("sdpa")
    sparse.set_conv_backend("puretorch")
    with cpu_generator():
        main(device=torch.device("npu:0"))


if __name__ == "__main__":
    from tianyi.models.trellis2_4b.infer import main

    run(main)
