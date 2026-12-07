"""Generate Stable Zero123 views on MLU590."""

from tianyi.models.stable_zero123 import infer
from tianyi.platforms.MLU_590.precision import set_precision

DEFAULT_SEED = infer.DEFAULT_SEED
NOMINAL_DISTANCE = infer.NOMINAL_DISTANCE
generate_views = infer.generate_views


def load_model(seed):
    set_precision()
    return infer.load_model(seed, device="mlu:0")


if __name__ == "__main__":
    infer.main(loader=load_model)
