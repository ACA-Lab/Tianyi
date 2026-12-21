# Set14 VAE reconstruction

```sh
python3 evaluation/set14_vae/evaluate.py --model furception_vae
```

The evaluator downloads the [Set14 4× pairs](https://huggingface.co/datasets/eugenesiow/Set14) and uses the high-resolution regions aligned with the 64 × 64 low-resolution center crops. There are 13 RGB crops of 256 × 256 and one `comic` crop of 248 × 256. The VAE reconstructs the high-resolution crop directly.

RGB PSNR and scikit-image RGB SSIM are computed on the full uint8 reconstruction, then averaged over the 14 images. The evaluator writes reconstructions, per-image scores and `metrics.json`.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 evaluator uses the same 14 crops and scorer.

```sh
python3 -m evaluation.set14_vae.evaluate_MUXIC500 --model furception_vae
```

The default output directory is `outputs/furception_vae/set14_vae_muxic500/`. [Furception VAE inference](../../tianyi/platforms/MUXI_C500/furception_vae/README.md)
