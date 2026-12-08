"""Sample ImageNet classes with TerDiT 600M on MetaX C500."""

import torch
import torch.distributed as dist
from fairscale.nn.model_parallel.initialize import initialize_model_parallel

from tianyi.models.imagenet_sampling import main
from tianyi.models.terdit_600m.infer import generate, load_model

if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl")
    try:
        initialize_model_parallel(1)
        main(load_model, generate, __doc__)
    finally:
        dist.destroy_process_group()
