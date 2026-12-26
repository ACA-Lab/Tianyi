"""Animate a reference image with Wan2.2 I2V A14B Q6_K on MLU590."""

from tianyi.platforms.MLU_590.wan_gguf import run_i2v

if __name__ == "__main__":
    run_i2v(
        "wan22_i2v_a14b_q6_k",
        __doc__,
        server_args=("--reserve-vram", "2", "--async-offload", "2"),
        image_node="7",
        prompt_node="5",
        seed_nodes=("10",),
        save_node="14",
    )
