"""Generate a 64 × 64 grayscale document image on MLU590."""

from tianyi.models.docugan.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
