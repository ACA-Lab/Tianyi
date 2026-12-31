from tianyi.platforms.Ascend_910B.ltxv import cpu_weights, run

if __name__ == "__main__":
    run("ltxv_095_q3_k_s", image_node="78", dequantize=cpu_weights)
