from tianyi.platforms.Ascend_910B.comfy_qwen import decode_weights, main


def nodes():
    from calcuis_nodes import NODE_CLASS_MAPPINGS, pig

    pig.load_gguf_sd = decode_weights(
        pig.load_gguf_sd, pig, "qwen-image-edit-q4_k_m.gguf"
    )
    return NODE_CLASS_MAPPINGS


if __name__ == "__main__":
    main(
        "calcuis_qwen_image_edit_gguf",
        ("78",),
        "60",
        prompt_node="76",
        seed_node="3",
        plugin=nodes,
        extra_args=("--bf16-unet",),
    )
