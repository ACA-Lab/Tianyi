"""Continue three road frames with Terra v2 on MLU590."""

import sys
from unittest.mock import patch

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.terra.sampling import TokenSampler


def run(*, evaluation=False):
    sys.modules["deepspeed"] = sys.modules["xformers"] = None
    set_precision()
    from tianyi.models.terra import infer

    def generate(images, trajectories, command, seed, count):
        with patch("torch.multinomial", TokenSampler(seed)):
            return infer.generate(images, trajectories, command, seed, count)

    if evaluation:
        from evaluation.terra_continuation.evaluate import main
    else:
        main = infer.main

    main(device="mlu", generate_fn=generate)


if __name__ == "__main__":
    run()
