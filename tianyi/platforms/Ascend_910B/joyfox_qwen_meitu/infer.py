from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import main
from tianyi.platforms.Ascend_910B.joyfox_qwen_meitu.fp8 import install_writeback


def nodes():
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    from geometry import NODE_CLASS_MAPPINGS

    install()
    install_writeback()
    return {**NODE_CLASS_MAPPINGS, "EmptySD3LatentImage": EmptySD3LatentImage}


if __name__ == "__main__":
    main(
        "joyfox_qwen_meitu",
        ("76",),
        "98",
        prompt_node="77",
        seed_node="3",
        plugin=nodes,
    )
