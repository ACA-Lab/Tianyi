from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "imagenetv2_watermark",
        ["watermark_anything"],
        "imagenetv2-watermark",
        python_paths={"watermark_anything": "/opt/tianyi/wam:/opt/wan"},
    )
