from tianyi.models.fal_ltx_audio_reactive.infer import audio_prompt
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main("fal_ltx_audio_reactive", image_node="30", format_prompt=audio_prompt)
