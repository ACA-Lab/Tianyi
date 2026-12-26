"""Run PanoDiT-Text with model offload on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    sys.modules.update(xformers=None, transformer_engine=None)
    from tianyi.models.hunyuanworld_panorama.infer import main

    main()
