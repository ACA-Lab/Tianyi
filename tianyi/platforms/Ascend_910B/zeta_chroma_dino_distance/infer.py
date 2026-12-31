import torch

from tianyi.models.zeta_chroma_dino_distance.custom_nodes.pixel_output import (
    PixelLatentToImage,
)
from tianyi.platforms.Ascend_910B.comfy_klein import main


def setup(work, config, graph):
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    return {
        "EmptySD3LatentImage": EmptySD3LatentImage.execute,
        "TianyiPixelLatentToImage": PixelLatentToImage().convert,
    }


if __name__ == "__main__":
    main(
        "zeta_chroma_dino_distance",
        prompt_node="4",
        seed_node="7",
        seed_field="seed",
        setup=setup,
    )
