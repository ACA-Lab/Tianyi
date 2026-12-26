"""Generate a video with Wan2.1 T2V 14B Q3_K_M on MLU590."""

from tianyi.platforms.MLU_590.wan_gguf import run

if __name__ == "__main__":
    run(
        "wan21_t2v_14b_q3_k_m",
        __doc__,
        server_args=("--reserve-vram", "2", "--async-offload", "2"),
        seed_nodes=("8",),
        seed_field="seed",
        save_node="11",
    )
