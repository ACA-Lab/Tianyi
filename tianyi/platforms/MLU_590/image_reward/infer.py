"""Score an image against a text prompt with ImageReward on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

# The frozen encoder uses plain PyTorch. Transformers can skip its DeepSpeed integration.
sys.modules.setdefault("deepspeed", None)

from tianyi.models.image_reward.infer import (  # noqa: E402, F401
    load,
    main,
    model_source,
)

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
