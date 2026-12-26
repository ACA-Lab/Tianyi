# SDXL VAE

The [SDXL VAE](https://huggingface.co/stabilityai/sdxl-vae) encodes an RGB image
and reconstructs it from the posterior mode. This entry downloads the
original Stability AI checkpoint and runs the encoder and decoder in FP32.

## Inference

Example input · [castle.jpg](../../../models/sdxl_vae/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/sdxl_vae/run.sh \
  --image /workspace/tianyi/models/sdxl_vae/castle.jpg \
  --output /outputs/reconstruction.png
```

## Evaluation

```bash
python3 evaluation/div2k_vae/evaluate_MLU590.py --model sdxl_vae
```

The evaluator downloads the DIV2K validation images and reconstructs the
512 × 512 center crops of images 0801–0900. It compares them with the
original crops using clean-mode FID, KID and pixel PSNR.
