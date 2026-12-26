from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import main


def nodes():
    import geometry
    import qwen_sampler

    install()
    return geometry.NODE_CLASS_MAPPINGS | qwen_sampler.NODE_CLASS_MAPPINGS


if __name__ == "__main__":
    main(
        "panelpainter",
        ("131",),
        "36",
        prompt_node="7",
        prompt_field="positive_prompt",
        seed_node="7",
        plugin=nodes,
    )
