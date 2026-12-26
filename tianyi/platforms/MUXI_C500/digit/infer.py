"""Run both autoregressive DiGIT stages on MetaX C500."""

import os

from tianyi.models.digit.infer import main

if __name__ == "__main__":
    os.environ["XFORMERS_DISABLED"] = "1"
    # The published Fairseq checkpoints contain OmegaConf metadata.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    main()
