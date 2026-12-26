"""Reconstruct a colored mesh with OpenLRM Objaverse Small on MetaX C500."""

import json
from pathlib import Path

from tianyi.models import openlrm
from tianyi.models.openlrm_obj_small import infer


def load_model():
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    # The archived DINO files have a different revision on Hugging Face.
    config["dino"]["revision"] = "f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"
    return openlrm.MeshInferrer(config, openlrm.load_obj_checkpoint)


if __name__ == "__main__":
    openlrm.run(load_model)
