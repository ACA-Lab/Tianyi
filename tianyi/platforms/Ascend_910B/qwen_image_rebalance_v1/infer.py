import sys
from unittest.mock import patch

from tianyi.platforms.Ascend_910B.comfy_quantization import install, install_writeback
from tianyi.platforms.Ascend_910B.comfy_qwen import configure

if __name__ == "__main__":
    with patch.object(sys, "argv", [sys.argv[0]]):
        configure()
        from tianyi.models.qwen_image_rebalance_v1.infer import main

        install()
        install_writeback()
    main()
