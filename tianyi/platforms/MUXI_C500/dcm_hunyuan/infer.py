"""Generate Hunyuan videos with the four-step DCM sampler on MetaX C500."""

import os

from tianyi.models.dcm_hunyuan.infer import main

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    main()
