from tianyi.platforms.Ascend_910B.comfy_klein import main

if __name__ == "__main__":
    main(
        "klein_sun_direction",
        image_node=("167", "174"),
        prompt_node="164",
        seed_node="163",
        save_node="176",
        copy_input=True,
    )
