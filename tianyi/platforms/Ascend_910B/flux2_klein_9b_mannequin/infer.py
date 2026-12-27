from tianyi.platforms.Ascend_910B.comfy_klein import main

if __name__ == "__main__":
    main(
        "flux2_klein_9b_mannequin",
        image_node="76",
        prompt_node="75:74",
        seed_node="75:73",
    )
