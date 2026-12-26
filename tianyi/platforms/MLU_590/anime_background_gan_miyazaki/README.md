# CartoonGAN Miyazaki on MLU590

[Miyazaki](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Miyazaki/tree/c93786c4e4766e43afd2949ca7314ccad61f1d79) applies a fixed cartoon style to a photograph. The checkpoint selects the style, so inference only needs an image.

## Inference

The first run downloads `miyazaki_hayao.pth` from Hugging Face.

Example input · [castle.jpg](../../../models/anime_background_gan_miyazaki/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/anime_background_gan_miyazaki/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_miyazaki/castle.jpg \
  --output /outputs/miyazaki.png
```

The MLU590 runs the same FP32 generator as [A100](../../../models/anime_background_gan_miyazaki/README.md). Images wider or taller than 1,280 pixels are resized with Lanczos, preserving the aspect ratio.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model anime_background_gan_miyazaki
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) selects 50 images from the downloaded benchmark and runs CartoonGAN on each one. Only the Judge reads the editing instructions. The normalized scores were **0.368** on MLU590 and **0.354** on A100.

Results are saved to `outputs/anime_background_gan_miyazaki/imgedit50-mlu590/metrics.json`.
