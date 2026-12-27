"""Release the motion and text encoders before loading the SSAE judge."""

import os
import sys

from tianyi.platforms.Ascend_910B.hy_motion_1_0.infer import (
    configure_device,
    load_model,
)


def main():
    stage = sys.argv.pop(1)
    if stage == "generate":
        from evaluation.hy_motion_ssae.generate import main as generate

        generate(load_pipeline=load_model)
        return
    if stage != "score":
        raise ValueError(f"Unknown SSAE stage {stage}")

    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    os.environ["HY_MOTION_ROOT"] = "/opt/tianyi/hy-motion"
    os.environ["NODE_PATH"] = "/opt/tianyi/hy-render/node_modules"
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/tianyi/hy-render/browsers"
    os.environ["PATH"] = "/opt/tianyi/hy-render/bin:" + os.environ["PATH"]
    from evaluation.hy_motion_ssae.score import main as score

    configure_device()
    score(device="npu:0")


if __name__ == "__main__":
    main()
