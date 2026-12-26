from tianyi.platforms.Ascend_910B.comfy_klein import main

if __name__ == "__main__":
    main(
        "flux2_klein_4b_nvfp4_edit",
        image_node="56",
        prompt_node="6",
        seed_node="25",
        copy_input=True,
    )
