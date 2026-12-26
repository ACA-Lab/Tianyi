"""Export a colored OpenLRM Mix-Large mesh on MLU590."""

from pathlib import Path

from tianyi.models import openlrm
from tianyi.models.openlrm_mix_large.infer import load_checkpoint
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).parents[3] / "models" / "openlrm_mix_large" / "config.json"


def load_model():
    set_precision()
    return openlrm.load_model(CONFIG, load_checkpoint)


if __name__ == "__main__":
    openlrm.run(load_model)
