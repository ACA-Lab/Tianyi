from tianyi.platforms.Ascend_910B.comfy_klein import main
from tianyi.platforms.Ascend_910B.klein_gguf import setup

if __name__ == "__main__":
    main(
        "quantstack_klein_9b_kv_gguf",
        image_node="5",
        prompt_node="8",
        seed_node="13",
        save_node="19",
        setup=setup,
    )
