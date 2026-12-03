"""Load the published OpenLRM checkpoints and export a colored mesh."""

import argparse
import json
from pathlib import Path

import openlrm
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from openlrm.models.modeling_lrm import ModelLRM
from openlrm.runners.infer.base_inferrer import Inferrer
from openlrm.runners.infer.lrm import LRMInferrer


def load_obj_checkpoint(config):
    path = hf_hub_download(**config["checkpoint"], filename="model.pth")
    state = torch.load(path, map_location="cpu", weights_only=False)
    kwargs = dict(state["kwargs"]["model"])
    kwargs["encoder_model_name"] = snapshot_download(
        **config["dino"],
        allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    )
    model = ModelLRM(**kwargs)
    weights = state["weights"]
    # The 1.0 checkpoints predate the decoder and upsampler rename.
    weights["pos_embed"] = weights.pop("transformer.pos_embed")
    weights["upsampler.weight"] = weights.pop("transformer.deconv.weight")
    weights["upsampler.bias"] = weights.pop("transformer.deconv.bias")
    model.load_state_dict(weights, strict=True)
    return model.eval()


class MeshInferrer(LRMInferrer):
    def __init__(self, config, load_checkpoint):
        Inferrer.__init__(self)
        self.cfg = OmegaConf.load(
            Path(openlrm.__file__).parents[1] / "configs" / config["preset"]
        )
        self.cfg.update({"render_views": 1, "render_size": 192, "frame_size": 1})
        self.model = load_checkpoint(config).to(self.device)

    def export(self, image, output):
        output.parent.mkdir(parents=True, exist_ok=True)
        self.infer_single(
            str(image),
            source_cam_dist=None,
            export_video=False,
            export_mesh=True,
            dump_video_path=None,
            dump_mesh_path=str(output),
        )


def load_model(config_path, load_checkpoint=load_obj_checkpoint):
    return MeshInferrer(json.loads(config_path.read_text()), load_checkpoint)


def run(load):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load().export(args.image, args.output)
