"""Generate video from the NVIDIA Wan2.2 FP8 release on MLU590."""

from tianyi.platforms.MLU_590.wan_modelopt import run


def load_pipeline(config):
    from tianyi.models.nvidia_wan22_t2v_a14b_fp8.infer import load_pipeline as load_wan

    return load_wan(config)


if __name__ == "__main__":
    run("nvidia_wan22_t2v_a14b_fp8", load_pipeline)
