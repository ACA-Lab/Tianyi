# SDXL VAE on MetaX C500

The SDXL autoencoder reconstructs an RGB image by encoding it and decoding the posterior mode with FP32. The script downloads the [published checkpoint](https://huggingface.co/stabilityai/sdxl-vae/tree/6f5909a7e596173e25d4e97b07fd19cdf9611c76).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [castle.jpg](../../../models/sdxl_vae/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_vae/run.sh \
  --image /workspace/tianyi/models/sdxl_vae/castle.jpg \
  --output /outputs/reconstruction.png
```

The [DIV2K evaluation](../../../../evaluation/div2k_vae/README.md) uses 100 validation images with 512 × 512 center crops and reports Clean-FID, KID, and RGB PSNR.

```sh
python3 -m evaluation.div2k_vae.evaluate_MUXIC500 --model sdxl_vae
```
