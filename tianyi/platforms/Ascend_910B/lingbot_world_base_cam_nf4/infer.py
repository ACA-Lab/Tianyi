import os

import torch
import torch_npu  # noqa: F401
from huggingface_hub import snapshot_download

from tianyi.models.lingbot_world_base_cam_nf4.infer import main


def load_pipeline(checkpoint):
    from generate_prequant import WanI2V_PreQuant

    root = snapshot_download(**checkpoint)
    return WanI2V_PreQuant(checkpoint_dir=root, t5_cpu=True)


if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    main(pipeline_loader=load_pipeline)
