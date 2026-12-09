"""Generate T2V-Turbo VC2 clips on MLU590."""

import json
import sys
from types import ModuleType

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


class InferenceModule(torch.nn.Module):
    """Supply the module properties used by the original VideoCrafter loader."""

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def save_hyperparameters(self, *args, **kwargs):
        pass


def main():
    requests = read_requests(__doc__)
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    lightning = ModuleType("pytorch_lightning")
    lightning.LightningModule = InferenceModule
    sys.modules["pytorch_lightning"] = lightning

    set_precision()
    torch.mlu.set_device(0)
    torch.set_num_threads(8)

    from tianyi.models.t2v_turbo_vc2.infer import MODEL, generate, load_pipeline

    config = json.loads((MODEL / "config.json").read_text())
    generate(load_pipeline(config, device="mlu:0"), requests, config["sampling"])


if __name__ == "__main__":
    main()
