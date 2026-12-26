"""Generate 480p videos with Kairos Robot 4B Distilled on MetaX C500."""

from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models import kairos_runtime
from tianyi.models.kairos_robot_distilled_480p import infer as distilled
from tianyi.platforms.MUXI_C500.kairos import configure


def main():
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Path(distilled.__file__).with_name("config.json")
    with sdpa_kernel(SDPBackend.MATH):
        kairos_runtime.run(
            config, __doc__, recover_awq=False, warmup=False, distributed_backend="gloo"
        )


if __name__ == "__main__":
    main()
