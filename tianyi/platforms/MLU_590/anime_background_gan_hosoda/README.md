# CartoonGAN Hosoda on MLU590

[Hosoda](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Hosoda/tree/088b541fd09b113b286fbd032b3ed3a77f5953ca) is a CartoonGAN checkpoint that turns photos into illustrated backgrounds.

## Inference

The first run downloads `hosoda_mamoru.pth` from Hugging Face.

Example input · [castle.jpg](../../../models/anime_background_gan_hosoda/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/anime_background_gan_hosoda/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_hosoda/castle.jpg \
  --output /outputs/hosoda.png
```

The MLU590 runs the same FP32 generator as [A100](../../../models/anime_background_gan_hosoda/README.md). Images wider or taller than 1,280 pixels are resized with Lanczos, preserving the aspect ratio.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model anime_background_gan_hosoda
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) selects 50 images from the downloaded benchmark and runs CartoonGAN on each one. Only the Judge reads the editing instructions. The normalized scores were **0.354** on MLU590 and **0.346** on A100.

Results are saved to `outputs/anime_background_gan_hosoda/imgedit50-mlu590/metrics.json`.
