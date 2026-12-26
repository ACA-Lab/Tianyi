from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import main


def nodes():
    from sdnq import NODE_CLASS_MAPPINGS

    install()
    return NODE_CLASS_MAPPINGS


if __name__ == "__main__":
    main(
        "qwen_image_edit_2511_sdnq",
        ("4",),
        "13",
        prompt_node="6",
        seed_node="11",
        plugin=nodes,
    )
