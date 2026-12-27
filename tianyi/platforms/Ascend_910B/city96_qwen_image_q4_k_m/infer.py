from functools import partial

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main

if __name__ == "__main__":
    main(
        "city96_qwen_image_q4_k_m",
        (),
        "102",
        prompt_node="100",
        seed_node="95",
        plugin=partial(gguf_nodes, "qwen-image-Q4_K_M.gguf"),
    )
