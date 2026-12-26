"""Edit an image with VINCIE-3B on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.vincie_3b.infer import edit, load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).resolve().parents[3] / "models/vincie_3b/config.json",
        __doc__,
    )
