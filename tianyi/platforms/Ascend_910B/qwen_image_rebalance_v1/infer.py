import sys
from unittest.mock import patch

from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import configure
from tianyi.platforms.Ascend_910B.joyfox_qwen_meitu.fp8 import install_writeback

if __name__ == "__main__":
    with patch.object(sys, "argv", [sys.argv[0]]):
        configure()
        from tianyi.models.qwen_image_rebalance_v1.infer import main

        install()
        install_writeback()
    main()
