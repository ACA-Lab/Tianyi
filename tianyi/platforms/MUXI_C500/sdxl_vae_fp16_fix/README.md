# SDXL VAE FP16 Fix on MetaX C500

This autoencoder reconstructs an RGB image by encoding it and decoding the posterior mode. The inference and evaluation use FP32 on both platforms. The script downloads the [published VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [castle.jpg](../../../models/sdxl_vae_fp16_fix/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_vae_fp16_fix/run.sh \
  --image /workspace/tianyi/models/sdxl_vae_fp16_fix/castle.jpg \
  --output /outputs/reconstruction.png
```

The [DIV2K evaluation](../../../../evaluation/div2k_vae/README.md) uses a 512 × 512 center crop of each of the 100 validation images and reports Clean-FID, KID, and RGB PSNR.

```sh
python3 -m evaluation.div2k_vae.evaluate_MUXIC500 --model sdxl_vae_fp16_fix
```
