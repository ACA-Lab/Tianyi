from functools import partial

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main

if __name__ == "__main__":
    main(
        "quantstack_qwen_image_edit_gguf",
        ("4",),
        "12",
        prompt_node="5",
        seed_node="10",
        plugin=partial(gguf_nodes, "Qwen_Image_Edit-Q6_K.gguf"),
    )
