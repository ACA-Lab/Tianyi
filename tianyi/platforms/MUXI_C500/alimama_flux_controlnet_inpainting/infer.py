"""Inpaint a photograph with Alimama FLUX ControlNet on MetaX C500."""

import json
import sys
from pathlib import Path

from tianyi.models.alimama_flux_controlnet_inpainting import source
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    config = Path(source.__file__).with_name("config.json")
    author = json.loads(config.read_text())["author"]
    sys.path.insert(0, str(source.fetch_source(**author)))

    from tianyi.models.alimama_flux_controlnet_inpainting.infer import (
        edit,
        load_pipeline,
    )

    run_cli(load_pipeline, edit, config, __doc__)
