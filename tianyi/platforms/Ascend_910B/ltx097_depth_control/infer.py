"""Guide LTX-Video with the depth map of a reference image."""

from pathlib import Path

from tianyi.models import ltx_iclora_control
from tianyi.models.ltx097_depth_control import infer
from tianyi.platforms.Ascend_910B.ltx_control import control_nodes


def main():
    root = Path("/opt/tianyi/ltx-workflow-nodes")
    plugins = [root / node for node in ("LTXVideo", "KJNodes", "VideoHelperSuite")]
    with control_nodes(ltx_iclora_control, plugins):
        ltx_iclora_control.run_control_workflow(
            Path(infer.__file__).parent, __doc__, infer.prepare_depth_clips
        )


if __name__ == "__main__":
    main()
