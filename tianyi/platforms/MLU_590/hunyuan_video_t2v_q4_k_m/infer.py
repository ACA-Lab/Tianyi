"""Run the HunyuanVideo T2V Q4_K_M workflow on MLU590."""

from tianyi.models.hunyuan_video_t2v_q4_k_m.infer import run
from tianyi.platforms.MLU_590.hunyuan_video_i2v_q4_1.infer import prepare


def prepare_server(work, config):
    prepare(work, config)
    config["server_args"].extend(
        [
            "--reserve-vram",
            "4",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--use-pytorch-cross-attention",
        ]
    )


if __name__ == "__main__":
    run(prepare_adapter=prepare_server, server_module=f"{__package__}.server")
