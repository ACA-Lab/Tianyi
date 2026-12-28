from evaluation.eurosat_knn.score import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", reload_support=True)
