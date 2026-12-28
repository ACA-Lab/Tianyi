"""Run the MSR-VTT continuation benchmark on Ascend 910B."""

import os

from evaluation.msrvtt_vidxtend.evaluate import main
from tianyi.platforms.Ascend_910B.vidxtend.infer import load_pipeline

if __name__ == "__main__":
    os.environ["PATH"] = "/opt/ffmpeg44/bin:" + os.environ["PATH"]
    main(device="npu:0", loader=load_pipeline)
