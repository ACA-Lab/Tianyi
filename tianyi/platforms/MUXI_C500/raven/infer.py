"""Run the RAVEN sampler with the C500 random stream aligned to A100."""

import os

from tianyi.models.raven.infer import main

if __name__ == "__main__":
    os.environ["PYTORCH_ENABLE_SAME_RAND_A100"] = "1"
    main()
