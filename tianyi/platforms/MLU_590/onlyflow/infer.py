"""Run OnlyFlow on MLU590 with model CPU offload."""

from tianyi.models.onlyflow.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu")
