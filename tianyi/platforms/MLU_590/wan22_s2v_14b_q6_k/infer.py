"""Generate speech-conditioned portrait clips on MLU590."""

from tianyi.models.wan22_s2v_14b_q6_k.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    main(
        custom_nodes="/opt/tianyi/comfy-gguf/custom_nodes",
        server_args=("--async-offload", "2"),
        prepare=headless_server,
    )
