from tianyi.platforms.Ascend_910B.ltx_gguf import run

if __name__ == "__main__":
    run(
        "vantage_ltx23_dev_q4",
        prompt_node="4",
        seed_nodes=("12",),
        save_node="21",
        native_noise=False,
        reuse_weights=True,
    )
