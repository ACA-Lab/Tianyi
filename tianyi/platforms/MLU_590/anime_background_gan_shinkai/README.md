# CartoonGAN Shinkai on MLU590

[Shinkai](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Shinkai/tree/d162ca947aab5aa943c3586bda550812831d5cf4) turns photos into illustrated backgrounds using the CartoonGAN generator. The style comes from the trained weights.

## Inference

The first run downloads `shinkai_makoto.pth` from Hugging Face.

Example input · [castle.jpg](../../../models/anime_background_gan_shinkai/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/anime_background_gan_shinkai/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_shinkai/castle.jpg \
  --output /outputs/shinkai.png
```

The MLU590 runs the same FP32 generator as [A100](../../../models/anime_background_gan_shinkai/README.md). Images wider or taller than 1,280 pixels are resized with Lanczos, preserving the aspect ratio.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model anime_background_gan_shinkai
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) selects 50 images from the downloaded benchmark and runs CartoonGAN on each one. Only the Judge reads the editing instructions. The normalized scores were **0.402** on MLU590 and **0.398** on A100.

Results are saved to `outputs/anime_background_gan_shinkai/imgedit50-mlu590/metrics.json`.
