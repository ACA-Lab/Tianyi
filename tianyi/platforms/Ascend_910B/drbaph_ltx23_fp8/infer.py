from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "drbaph_ltx23_fp8",
        image_node="269",
        prompt_node="319",
        prompt_key="value",
        seed_nodes=("277",),
        save_node="75",
    )
