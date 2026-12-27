from tianyi.platforms.Ascend_910B.comfy_klein import main

if __name__ == "__main__":
    main(
        "flux2_dev_nvfp4_edit",
        image_node="140",
        prompt_node="123",
        seed_node="125",
        copy_input=True,
    )
