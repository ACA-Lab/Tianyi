from functools import partial

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main

if __name__ == "__main__":
    main(
        "vantage_qwen_image_edit_2511_gguf",
        ("4",),
        "13",
        prompt_node="6",
        seed_node="11",
        plugin=partial(gguf_nodes, "Qwen-Image-Edit-2511-Q4_K_M.gguf"),
    )
