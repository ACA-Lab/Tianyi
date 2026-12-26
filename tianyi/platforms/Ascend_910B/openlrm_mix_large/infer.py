import json
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from tianyi.platforms.Ascend_910B.openlrm import load, run


def load_mix(config):
    from openlrm.models.modeling_lrm import ModelLRM

    weights = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=["config.json", "model.safetensors"]
        )
    )
    model = ModelLRM(**json.loads((weights / "config.json").read_text()))
    model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True)
    return model.eval()


def load_model():
    return load("openlrm_mix_large", load_mix)


if __name__ == "__main__":
    run(load_model)
