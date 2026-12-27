"""Run RAVEN's four-step validation on a single Ascend 910B."""

from pathlib import Path

import torch
import torch_npu  # noqa: F401
from common.config import CfgNode
from common.logging import Logger
from common.model import build_models
from projects.wan_t2v.meta_models.causal_wan_t2v_dmd import CausalWanT2VDMD

from tianyi.models.raven.author_cli import keep_local_videos
from tianyi.models.raven.infer import main


def load_models(config):
    models = build_models(config)
    backbone = models["backbone"].eval().bfloat16()
    backbone.time_embedding.float()
    backbone.time_projection.float()
    backbone.head.head.float()
    for layer in backbone.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.float()
    models["text_encoder"].eval().bfloat16()
    return models


class Raven:
    def __init__(self):
        self.models = None
        Logger.log_video = keep_local_videos

    @torch.no_grad()
    def __call__(self, config_path, overrides):
        config = CfgNode.from_file(config_path)
        config.merge_from_list(list(map(str, overrides)))
        for name in ("backbone", "text_encoder"):
            del config.models[name].placement["fsdp"]
        if self.models is None:
            self.models = load_models(config.models)
        Logger.iter_dir = lambda *args, **kwargs: Path(config.persistence.output_dir)
        CausalWanT2VDMD(config).validate(
            {"config": config, "models": self.models, "step": 0}
        )


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = torch.npu.conv.allow_hf32 = False
    torch.set_num_threads(4)
    main(Raven())
