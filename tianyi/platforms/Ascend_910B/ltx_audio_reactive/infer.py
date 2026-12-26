from tianyi.models.ltx_audio_reactive.infer import audio_prompt
from tianyi.platforms.Ascend_910B.comfy_ltx import main

if __name__ == "__main__":
    main("ltx_audio_reactive", image_node="30", format_prompt=audio_prompt)
