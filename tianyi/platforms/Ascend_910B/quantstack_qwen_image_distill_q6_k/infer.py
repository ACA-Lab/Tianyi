from functools import partial

from tianyi.platforms.Ascend_910B.comfy_qwen import gguf_nodes, main

if __name__ == "__main__":
    main(
        "quantstack_qwen_image_distill_q6_k",
        (),
        "10",
        prompt_node="4",
        seed_node="8",
        plugin=partial(gguf_nodes, "Qwen_Image_Distill-Q6_K.gguf"),
    )
