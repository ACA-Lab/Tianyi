"""Edit an image with Qwen-Image-Edit-2509 and DiffSynth ControlNet."""

import json
from pathlib import Path

from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.comfy_qwen import configure


def main():
    requests = read_requests(__doc__)
    configure()
    from tianyi.models.qwen_edit_2509_workflow.infer import edit, load_pipeline

    model = Path(__file__).resolve().parents[3] / "models/qwen_edit_2509_workflow"
    config = json.loads((model / "config.json").read_text())
    pipe = load_pipeline(config)
    for request in requests:
        edit(pipe, request, config["sampling"])


if __name__ == "__main__":
    main()
