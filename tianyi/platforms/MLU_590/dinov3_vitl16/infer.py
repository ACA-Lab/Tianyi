"""Extract the DINOv3 ViT-L/16 CLS embedding on MLU590."""

from tianyi.models.dinov3_vitl16.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
