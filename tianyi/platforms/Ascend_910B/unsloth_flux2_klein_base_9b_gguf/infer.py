from tianyi.platforms.Ascend_910B.comfy_klein import main
from tianyi.platforms.Ascend_910B.klein_gguf import setup

if __name__ == "__main__":
    main(
        "unsloth_flux2_klein_base_9b_gguf",
        image_node="76",
        prompt_node="92:113",
        seed_node="92:105",
        save_node="94",
        setup=setup,
    )
