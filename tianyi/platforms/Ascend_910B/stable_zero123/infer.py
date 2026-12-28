"""Generate novel views with Stable Zero123 on Ascend 910B."""

from tianyi.models.stable_zero123 import infer
from tianyi.platforms.Ascend_910B.zero123_ddim import load_ddim

DEFAULT_SEED = infer.DEFAULT_SEED
NOMINAL_DISTANCE = infer.NOMINAL_DISTANCE
generate_views = infer.generate_views


def load_model(seed):
    return load_ddim(infer.load_model, seed)


if __name__ == "__main__":
    infer.main(loader=load_model)
