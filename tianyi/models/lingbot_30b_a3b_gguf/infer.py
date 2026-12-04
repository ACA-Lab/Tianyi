"""Generate videos with the LingBot 30B-A3B Q3_K_M ComfyUI workflow."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp_h264


def format_caption(prompt):
    caption = {
        "comprehensive_description": {
            "scene_content_description": prompt,
            "camera_movement_description": "",
        },
        "prominent_elements": [
            {
                "name": "scene",
                "description": prompt,
                "actions": [{"timestamp": "[0.0s - 5.0s]", "action": ""}],
                "location": "",
                "relative_size": "",
                "shape_and_color": "",
                "texture": "",
                "appearance_details": "",
                "relationship": "",
                "orientation": "",
                "pose": "",
                "expression": "",
                "clothing": "",
                "gender": "",
                "skin_tone_and_texture": "",
                "number_of_objects": "1",
            }
        ],
        "camera_info": {
            "color": "Natural",
            "frame_size": "Medium",
            "shot_type_angle": "Eye level",
            "lens_size": "Medium",
            "composition": "Center",
            "lighting": "Soft light",
            "lighting_type": "Sunny",
        },
    }
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "2",
        __doc__,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="4",
        prompt_key="prompt",
        format_prompt=format_caption,
        encode=partial(
            encode_webp_h264,
            fps=24,
            preset="veryfast",
            crf=0,
            faststart=True,
            pixel_format="yuv444p",
        ),
    )
