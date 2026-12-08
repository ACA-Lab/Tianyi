"""Run RMBG-2.0 without accelerator packages in the shared MLU image."""

import sys

if __name__ == "__main__":
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None
    from tianyi.models.rmbg2_masks.prepare import main

    main(verify_masks=False)
