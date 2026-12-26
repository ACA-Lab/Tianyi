from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate(
        "commons_portraits",
        ["clearreality_v1", "ultrasharp", "ultrasharp_v2"],
        "commons-portraits",
    )
