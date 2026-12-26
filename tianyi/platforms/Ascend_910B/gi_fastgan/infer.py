from tianyi.models.gi_fastgan.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.gan import freeze_spectral_norm, latent

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", prepare=freeze_spectral_norm, draw=latent)
