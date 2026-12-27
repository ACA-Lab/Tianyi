from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "invsr",
        ["invsr"],
        "portraits",
        python_paths={"invsr": "/opt/tianyi/invsr/src:/opt/tianyi/invsr:/opt/sdxl030"},
    )
