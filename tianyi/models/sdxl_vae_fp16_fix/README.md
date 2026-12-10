# SDXL VAE FP16 Fix

Encode an RGB image and decode its posterior mode without sampling. The evaluated pipeline uses FP32 for both the encoder and decoder. [Checkpoint](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sdxl_vae_fp16_fix/run.sh --image /workspace/tianyi/models/sdxl_vae_fp16_fix/castle.jpg --output /outputs/reconstruction.png
python3 evaluation/div2k_vae/evaluate.py --model sdxl_vae_fp16_fix
```

On one A100, all 100 DIV2K validation crops were reconstructed at 512 × 512. Clean-FID was **18.262431**, polynomial KID was **-0.007826**, and mean RGB PSNR was **26.813247 dB**. [Evaluation](../../../evaluation/div2k_vae/README.md)
