import torch

from tianyi.platforms.Ascend_910B.comfy_klein import main


def setup(work, config, graph):
    from comfy_extras.nodes_cond import T5TokenizerOptions
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    return {
        "EmptySD3LatentImage": EmptySD3LatentImage.execute,
        "T5TokenizerOptions": T5TokenizerOptions.execute,
    }


if __name__ == "__main__":
    main(
        "spark_chroma_preview",
        prompt_node="74",
        seed_node="68",
        save_node="81",
        setup=setup,
    )
