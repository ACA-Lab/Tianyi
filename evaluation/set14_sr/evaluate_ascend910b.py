from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    evaluate("set14_sr", ["animesharp_v4_x2", "animesharp_x4"], "set14")
