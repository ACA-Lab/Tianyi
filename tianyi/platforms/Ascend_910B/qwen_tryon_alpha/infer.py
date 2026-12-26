"""Apply the FoxBaze try-on LoRA to a person and garment board."""

from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import main


def nodes():
    from KJResize import NODE_CLASS_MAPPINGS

    install()
    return NODE_CLASS_MAPPINGS


if __name__ == "__main__":
    main(
        "qwen_tryon_alpha",
        ("170",),
        "116",
        prompt_node="121",
        seed_node="122",
        plugin=nodes,
    )
