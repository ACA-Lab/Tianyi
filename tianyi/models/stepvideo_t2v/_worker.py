"""Run a StepVideo T2V tensor-parallel worker."""

from xfuser.model_executor.models.customized.step_video_t2v.tp_applicator import (
    TensorParallelApplicator,
)

from tianyi.models.stepvideo_t2v.infer import CONFIG
from tianyi.models.stepvideo_worker import generate

if __name__ == "__main__":
    generate(CONFIG, TensorParallelApplicator)
