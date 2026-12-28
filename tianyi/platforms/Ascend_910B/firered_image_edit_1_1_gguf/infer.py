from functools import partial

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main

if __name__ == "__main__":
    main(
        "firered_image_edit_1_1_gguf",
        ("4",),
        "13",
        prompt_node="6",
        seed_node="11",
        plugin=partial(gguf_nodes, "FireRed-Image-Edit-1.1-Q4_K_M.gguf"),
    )
