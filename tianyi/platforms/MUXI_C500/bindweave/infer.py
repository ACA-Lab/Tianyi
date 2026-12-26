"""Generate BindWeave videos with online Qwen2.5-VL features on MetaX C500."""

from unittest.mock import patch

from tianyi.models.bindweave import infer
from tianyi.models.comfy_video import comfy_server
from tianyi.platforms.MUXI_C500.bindweave.vision_sdpa import configure


def bindweave_server(work, _args):
    # The shared image also has a WanVideoWrapper for other Wan workflows.
    return comfy_server(
        work,
        [
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-BindWeave",
            "load_qwen_feature.py",
        ],
    )


if __name__ == "__main__":
    configure()
    with patch.object(infer, "comfy_server", bindweave_server):
        infer.main()
