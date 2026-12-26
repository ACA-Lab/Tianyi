"""Generate a ConFlux chest CT volume on MLU590."""

from pipeline import DEVICE

from tianyi.models.conflux import infer
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    infer.DEVICE = DEVICE
    infer.main()
