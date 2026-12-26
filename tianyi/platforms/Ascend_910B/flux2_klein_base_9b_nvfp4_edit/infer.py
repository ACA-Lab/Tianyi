from tianyi.platforms.Ascend_910B.comfy_klein import main

if __name__ == "__main__":
    main(
        "flux2_klein_base_9b_nvfp4_edit",
        image_node="76",
        prompt_node="74",
        seed_node="73",
    )
