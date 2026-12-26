from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate("portrait_gray_sr", ["keras_espcn"], "portrait-gray-sr")
