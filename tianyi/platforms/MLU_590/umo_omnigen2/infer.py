"""Edit an RGB image with UMO for OmniGen2 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.umo_omnigen2.infer import edit, load_pipeline

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, adapter_device="cpu", offload_device="mlu:0"),
        edit,
        Path(__file__).resolve().parents[3] / "models/umo_omnigen2/config.json",
        __doc__,
    )
