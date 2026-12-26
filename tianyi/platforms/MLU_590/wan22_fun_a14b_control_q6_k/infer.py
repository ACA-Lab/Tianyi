"""Generate a clip from a driving video, a reference image and a caption."""

from tianyi.platforms.MLU_590.wan_gguf import run_i2v

if __name__ == "__main__":
    run_i2v(
        "wan22_fun_a14b_control_q6_k",
        __doc__,
        server_args=("--reserve-vram", "2", "--async-offload", "2"),
        restart_server=True,
        copy_input=True,
        image_node="7",
        control_node="15",
        prompt_node="5",
        seed_nodes=("10",),
        save_node="14",
    )
