"""Run both DiGIT stages on the NPU exposed by the launcher."""

import os

from tianyi.models.digit.infer import main

if __name__ == "__main__":
    os.environ.update(
        XFORMERS_DISABLED="1",
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )
    main(device_type="npu")
