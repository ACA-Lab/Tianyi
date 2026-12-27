from tianyi.platforms.Ascend_910B.ltx_gguf import run

if __name__ == "__main__":
    run(
        "abiray_sulphur_2_q4_k_m",
        prompt_node="30",
        seed_nodes=("2",),
        save_node="45",
        native_noise=True,
        reuse_weights=False,
    )
