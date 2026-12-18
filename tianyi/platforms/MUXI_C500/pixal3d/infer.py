"""Generate a textured Pixal3D mesh on one MetaX C500."""

import torch
from pixal3d.modules.attention import config as attention
from pixal3d.modules.sparse import config as sparse


def configure():
    torch.set_num_threads(6)
    attention.set_backend("sdpa")
    sparse.set_attn_backend("sdpa")
    sparse.set_conv_backend("puretorch")


if __name__ == "__main__":
    from tianyi.models.pixal3d.infer import main

    configure()
    main()
