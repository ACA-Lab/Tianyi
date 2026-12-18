"""Answer a question about a video with Cosmos Reason1 on MLU590."""

import sys
from unittest.mock import patch

from tianyi.platforms.MLU_590.cosmos_reason1_7b.resize import resize_video
from tianyi.platforms.MLU_590.cosmos_reason1_7b.sampling import TokenSampling
from tianyi.platforms.MLU_590.precision import set_precision


def run(*, evaluation=False):
    sys.modules["deepspeed"] = None
    set_precision()
    from qwen_vl_utils.vision_process import transforms

    from tianyi.models.cosmos_reason1_7b import infer

    def generate(model, processor, inputs, *, seed, **sampling):
        with patch("torch.multinomial", TokenSampling(seed)):
            return infer.generate(model, processor, inputs, seed=seed, **sampling)

    if evaluation:
        from evaluation.robovqa.score import main
    else:
        main = infer.main

    with patch.object(transforms.functional, "resize", resize_video):
        main(device="mlu:0", generate_fn=generate)


if __name__ == "__main__":
    run()
