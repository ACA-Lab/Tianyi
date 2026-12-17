"""Generate HY-OmniWeaving videos from the shared Q5 checkpoint on MLU590."""

import sys

from tianyi.models.hy_omniweaving_hlwq_q5.infer import generate
from tianyi.models.hy_omniweaving_hlwq_q5.weights import COMPONENTS, cache_path


def prepared_weights(config):
    root = cache_path(config)
    for name in COMPONENTS.values():
        if not (root / name).is_file():
            raise FileNotFoundError(
                f"Missing {name} in {root}. Prepare the Q5 weights on A100 first."
            )
    return root


if __name__ == "__main__":
    generate(
        [sys.executable, "/opt/tianyi/omniweaving-q5/generate.py"], prepared_weights
    )
