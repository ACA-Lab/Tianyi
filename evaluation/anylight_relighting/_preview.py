"""Create the first AnyLight reference with the author's Material Preview LoRA."""

import json
from pathlib import Path

from tianyi.platforms.MLU_590.anylight.infer import CONFIG, load_adapters

PREVIEW = {
    "repo_id": "lilylilith/QIE-2511-To_Material_Preview_Render",
    "revision": "5022085e8cac4255902d36ca86f5f5b1c996ba15",
    "filename": "qwen-edit-2511-to-material-preview.safetensors",
}


def main():
    from PIL import Image

    from tianyi.models.diffusers_img2img import sample_image

    root = Path("/outputs")
    folder = root / "inputs/material_preview"
    folder.mkdir(parents=True, exist_ok=True)
    samples = {
        index: folder / f"{index:02d}_image1_material_preview.png"
        for index in range(1, 51)
    }
    pending = {index: path for index, path in samples.items() if not path.is_file()}
    if not pending:
        return
    config = json.loads(CONFIG.read_text())
    pipe = load_adapters(
        {"material_preview": PREVIEW, "lightning": config["loras"]["lightning"]}
    )
    pipe.enable_sequential_cpu_offload(device="mlu:0")
    for index, path in pending.items():
        temporary = path.with_suffix(".tmp.png")
        request = {
            "seed": 41 + index,
            "prompt": "Turn the image into a preview render.",
            "output": temporary,
        }
        with Image.open(root / "hy3d" / f"{index}_image.png") as source:
            sample_image(
                pipe,
                request,
                {"num_inference_steps": 8},
                source.convert("RGB"),
                generator_device="cpu",
            )
        temporary.replace(path)


if __name__ == "__main__":
    main()
