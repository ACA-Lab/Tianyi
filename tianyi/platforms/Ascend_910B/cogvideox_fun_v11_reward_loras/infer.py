from tianyi.models.cogvideox_fun_v11_reward_loras.infer import main
from tianyi.platforms.Ascend_910B.cogvideox_fun import npu_sampling

if __name__ == "__main__":
    with npu_sampling():
        main(device="npu:0")
