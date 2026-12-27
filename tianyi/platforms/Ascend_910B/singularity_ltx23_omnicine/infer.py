from tianyi.platforms.Ascend_910B.comfy_ltx import main, restoration_decode

if __name__ == "__main__":
    main(
        "singularity_ltx23_omnicine",
        image_node="24",
        copy_input=True,
        handlers={"UnloadAndDecodeLTX": restoration_decode},
    )
