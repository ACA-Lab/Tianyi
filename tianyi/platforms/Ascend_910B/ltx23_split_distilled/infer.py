from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main("ltx23_split_distilled", image_node="8", prompt_node="4", copy_input=True)
