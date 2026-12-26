# VA-VAE ImageNet 256 on MetaX C500

VA-VAE compresses a 256 × 256 RGB image into a latent grid and reconstructs the image from that grid. The C500 and A100 entry points use the same FP32 checkpoint and decode the mode of the encoder's posterior. [Model weights](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2/tree/ad411904d4a3631e2dc81f9704ede3424f4ffa10)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face.

Example input · [bench-blurred.png](../../../models/vavae_imagenet256/bench-blurred.png)

```bash
bash tianyi/platforms/MUXI_C500/vavae_imagenet256/run.sh \
  --image /workspace/tianyi/models/vavae_imagenet256/bench-blurred.png \
  --output /outputs/vavae.png
```

## Evaluation

```bash
python3 -m evaluation.imagenet_vavae.evaluate_MUXIC500
```

Evaluation uses 100 held-out ImageNet validation images. It reports FID and KID for the paired sets along with per-image PSNR, SSIM and MAE. C500 scored **14.0355** FID, compared with **14.0152** on A100. [Evaluation](../../../../evaluation/imagenet_vavae)
