from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "portrait_sr",
        ["aura_sr_v2"],
        "portrait-sr",
        python_paths={"aura_sr_v2": "/opt/tianyi/aura-sr"},
    )
