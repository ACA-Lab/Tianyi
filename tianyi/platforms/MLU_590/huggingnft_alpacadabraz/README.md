# HuggingNFT Alpacadabraz on MLU590

The Lightweight GAN generates unconditional 128×128 RGB images. It uses the same Alpacadabraz checkpoint and 256-dimensional normal latents as A100, with one seed per image. MLU590 draws the latents on the accelerator. [Model checkpoint](https://huggingface.co/huggingnft/alpacadabraz/tree/be55d707be261b551024b10aea29f0af658ab1d9)

## Inference

Run from the repository root with the shared MLU590 image. The command generates one image with seed 42.

```sh
bash tianyi/platforms/MLU_590/huggingnft_alpacadabraz/run.sh --seed 42 --output-dir /outputs/huggingnft_alpacadabraz
```

## Evaluation

The evaluation compares 10,000 generated images with 49,859 CC0 Nouns avatars at 32×32. The archived MLU590 run recorded **FID 159.0095** and **KID 0.183016 ± 0.002232**. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_alpacadabraz
```
