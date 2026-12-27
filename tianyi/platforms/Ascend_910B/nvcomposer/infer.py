"""Generate novel views with NVComposer on Ascend 910B."""

import torch
import torch_npu  # noqa: F401
from huggingface_hub import hf_hub_download

from tianyi.models.nvcomposer.infer import build_model, main


def load_model(config):
    checkpoint = hf_hub_download(**config["checkpoint"])
    model = build_model().half()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state)
    return model.to("npu").eval()


if __name__ == "__main__":
    torch.npu.set_device(0)
    main(load_model)
