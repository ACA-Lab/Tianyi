"""Continue eight RGB frames with VidXTend on MLU590."""

import sys

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None

    import torch

    from tianyi.models.vidxtend.infer import main
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.set_num_threads(8)
    main(device="mlu")
