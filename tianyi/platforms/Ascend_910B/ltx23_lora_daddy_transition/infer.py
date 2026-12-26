from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main(
        "ltx23_lora_daddy_transition", image_node="7", prompt_node="4", copy_input=True
    )
