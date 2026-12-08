"""Generate a 112 × 112 portrait with Vec2Face on MLU590."""

from tianyi.models.vec2face.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
