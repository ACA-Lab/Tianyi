from evaluation.nuscenes_commavq.score import main
from tianyi.platforms.Ascend_910B.commavq_gpt2m.infer import configure

if __name__ == "__main__":
    configure()
    main(device="npu:0")
