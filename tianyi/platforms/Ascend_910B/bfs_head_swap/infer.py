from tianyi.models.bfs_head_swap.infer import prepare_rmbg
from tianyi.platforms.Ascend_910B.comfy_klein import main


def setup(work, config, graph):
    import folder_paths

    prepare_rmbg(work, config)
    folder_paths.models_dir = str(work / "models")
    import AILab_RMBG

    AILab_RMBG.device = "npu:0"
    for node in graph.values():
        if node["class_type"] == "ResizeImageMaskNode":
            inputs = node["inputs"]
            inputs["resize_type"] = {
                "resize_type": inputs["resize_type"],
                "megapixels": inputs.pop("resize_type.megapixels"),
            }
    return {"RMBG": AILab_RMBG.RMBG().process_image}


if __name__ == "__main__":
    main(
        "bfs_head_swap",
        image_node=("76", "81"),
        prompt_node="117",
        seed_node="110",
        save_node="163",
        copy_input=True,
        setup=setup,
    )
