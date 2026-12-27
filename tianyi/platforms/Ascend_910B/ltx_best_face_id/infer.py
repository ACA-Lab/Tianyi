from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "ltx_best_face_id",
        image_node="12",
        seed_nodes=("14",),
        save_node="23",
        copy_input=True,
        native_noise=True,
    )
