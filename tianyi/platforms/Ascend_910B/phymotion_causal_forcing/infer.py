"""Run the PhyMotion sampler in a single Ascend process."""

import os

from tianyi.models.phymotion_causal_forcing.infer import main

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["XFORMERS_DISABLED"] = "1"
    main(launcher=())
