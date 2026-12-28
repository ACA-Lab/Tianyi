from functools import partial

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main

if __name__ == "__main__":
    main(
        "unsloth_qwen_image_2512_q4_k_m",
        (),
        "10",
        prompt_node="4",
        seed_node="8",
        plugin=partial(gguf_nodes, "qwen-image-2512-Q4_K_M.gguf"),
    )
