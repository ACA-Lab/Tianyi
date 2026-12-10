# SDXL VAE

Encode an RGB image and decode its posterior mode without sampling. The evaluated pipeline uses FP32 for both the encoder and decoder. [Checkpoint](https://huggingface.co/stabilityai/sdxl-vae/tree/6f5909a7e596173e25d4e97b07fd19cdf9611c76)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_vae/run.sh --image /workspace/tianyi/models/sdxl_vae/castle.jpg --output /outputs/reconstruction.png
python3 evaluation/div2k_vae/evaluate.py --model sdxl_vae
```

On one A100, all 100 DIV2K validation crops were reconstructed at 512 × 512. Clean-FID was **18.470086**, polynomial KID was **-0.007820**, and mean RGB PSNR was **26.810228 dB**. [Evaluation](../../../evaluation/div2k_vae/README.md)
