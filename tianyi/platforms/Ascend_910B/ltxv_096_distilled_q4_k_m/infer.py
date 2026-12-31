from tianyi.platforms.Ascend_910B.ltxv import cpu_weights, run

if __name__ == "__main__":
    run("ltxv_096_distilled_q4_k_m", image_node="78", dequantize=cpu_weights)
