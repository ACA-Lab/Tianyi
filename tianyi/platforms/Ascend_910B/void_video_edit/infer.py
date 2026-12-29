"""Run VOID pass 1 with the same initial latent as the A100 pipeline."""

from unittest.mock import patch

from videox_fun.pipeline import pipeline_cogvideox_fun_inpaint

from tianyi.models.void_video_edit.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise

if __name__ == "__main__":
    use_fp32()
    with patch.object(pipeline_cogvideox_fun_inpaint, "randn_tensor", sfu_noise):
        main()
