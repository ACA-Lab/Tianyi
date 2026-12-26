from tianyi.models.ceyda_butterfly_gan.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.huggingnft import latents

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", sample=latents)
