from tianyi.platforms.Ascend_910B.comfy_klein import main
from tianyi.platforms.Ascend_910B.klein_gguf import setup

if __name__ == "__main__":
    main(
        "unsloth_flux2_klein_9b_gguf",
        image_node="76",
        prompt_node="75:74",
        seed_node="75:73",
        save_node="9",
        setup=setup,
    )
