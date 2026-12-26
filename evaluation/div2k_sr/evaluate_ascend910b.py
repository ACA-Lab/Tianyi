from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate("div2k_sr", ["swin2sr_classical_x2", "swin2sr_lightweight_x2"], "div2k-sr")
