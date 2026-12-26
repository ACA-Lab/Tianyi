# SDXL VAE FP16 Fix on MLU590

SDXL VAE FP16 Fix is an SDXL autoencoder checkpoint. The MLU590 runner encodes RGB inputs and decodes the posterior mode in FP32.

## Inference

The reconstruction is saved at `outputs/reconstruction.png`.

Example input · [castle.jpg](../../../models/sdxl_vae_fp16_fix/castle.jpg)

```sh
tianyi/platforms/MLU_590/sdxl_vae_fp16_fix/run.sh \
  --image /workspace/tianyi/models/sdxl_vae_fp16_fix/castle.jpg \
  --output /outputs/reconstruction.png
```

## Evaluation

The evaluator reconstructs 100 center crops of 512 × 512 from DIV2K validation images. It reports RGB PSNR, FID, and KID in `outputs/sdxl_vae_fp16_fix/div2k-mlu590/metrics.json`.

```sh
python3 evaluation/div2k_vae/evaluate_MLU590.py --model sdxl_vae_fp16_fix
```
