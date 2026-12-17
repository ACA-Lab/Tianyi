"""Generate the 30 DreamMat queries in fixture order."""

import json
import os
from pathlib import Path

from tianyi.platforms.MLU_590.dreammat.infer import generate, load_pipeline


def main():
    controls = Path(os.environ["HF_HOME"]) / "tianyi/dreammat/controls"
    if not controls.is_dir():
        raise FileNotFoundError(
            f"Missing DreamMat controls at {controls}. Run the Blender preparation on A100 first."
        )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    pipeline = load_pipeline()
    for position, fixture in enumerate(fixtures):
        label = fixture["label"].replace("_", " ")
        prompt = f"Photorealistic studio product rendering of {label}, neutral background, soft studio lighting."
        image = generate(
            pipeline, controls / f"object_{position:03d}", prompt, 42 + position
        )
        image.save(f"/outputs/generated_{position:03d}.png")


if __name__ == "__main__":
    main()
