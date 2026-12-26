# ArtGAN on MLU590

ArtGAN generates 64×64 paintings from random noise. This port uses the same HugGAN checkpoint, CPU seed sequence and 128-image generation batch as A100. [HugGAN weights](https://huggingface.co/huggan/ArtGAN/tree/6fdbe9b277300fee0b593cdfb1f68a7b8ca6d627)

## Inference

Run from the repository root with the shared MLU590 image. This command saves `00000.png` under `outputs/artgan/`.

```sh
bash tianyi/platforms/MLU_590/artgan/run.sh --seed 42 --output-dir /outputs/artgan
```

## Evaluation

The evaluation generates 10,000 paintings and downloads the frozen set of 2,911 paintings from the National Gallery of Art. Inception extracts features on the MLU and KID uses FP64 on the CPU. The archived MLU run recorded **KID 0.175633 ± 0.003058** and **FID 205.787917**. [NGA collection metadata](https://github.com/NationalGalleryOfArt/opendata/tree/de7012082a4650f7351bfef70f62c1a98a901741)

```sh
python3 evaluation/nga_artgan/evaluate_MLU590.py --model artgan
```
