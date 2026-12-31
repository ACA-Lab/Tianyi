from tianyi.platforms.Ascend_910B.qwen_edit import edit_noise, main

if __name__ == "__main__":
    with edit_noise():
        main("qwen_edit_white_to_scene", lightning=True, staged=True, eager_rms=True)
