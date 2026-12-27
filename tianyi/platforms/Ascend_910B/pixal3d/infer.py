"""Generate a textured GLB on one Ascend 910B."""

import torch
from pixal3d.modules.attention import config as attention
from pixal3d.modules.sparse import config as sparse

from ..cpu_noise import cpu_generator
from ..device import use_fp32


def run(main):
    use_fp32()
    torch.set_num_threads(4)
    attention.set_backend("sdpa")
    sparse.set_attn_backend("sdpa")
    sparse.set_conv_backend("puretorch")
    with cpu_generator():
        main()


if __name__ == "__main__":
    from tianyi.models.pixal3d.infer import main

    run(main)
