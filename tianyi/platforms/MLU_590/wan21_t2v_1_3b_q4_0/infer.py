"""Generate a video with Wan2.1 T2V 1.3B Q4_0 on MLU590."""

from tianyi.platforms.MLU_590.wan_gguf import run

if __name__ == "__main__":
    run(
        "wan21_t2v_1_3b_q4_0",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="11",
    )
