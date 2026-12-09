"""Run the FastWan QAD SA2 dense BF16 workflow on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules["transformer_engine"] = None

    from tianyi.models.fastwan_qad_1_3b_sa2.infer import main

    set_precision()
    main(__doc__)
