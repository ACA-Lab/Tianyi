"""Generate 128 × 128 portraits with FaceGen v1 on MLU590."""

from tianyi.models.facegen_v1.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
