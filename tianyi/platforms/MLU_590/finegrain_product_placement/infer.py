"""Place a product cutout in a scene on MLU590."""

import sys

if __name__ == "__main__":
    for backend in ("xformers", "deepspeed", "transformer_engine"):
        sys.modules[backend] = None

    from tianyi.models.finegrain_product_placement.infer import main
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    main(device="mlu:0")
