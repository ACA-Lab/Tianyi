from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "ltx23_10eros_int8_convrot",
        image_node="8",
        prompt_node="4",
        copy_input=True,
        seed_nodes=("14",),
        save_node="23",
        native_noise=True,
    )
