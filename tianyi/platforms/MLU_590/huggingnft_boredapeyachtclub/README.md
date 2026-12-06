# HuggingNFT Bored Ape Yacht Club on MLU590

This Lightweight GAN generates 256×256 avatars from 256-dimensional normal noise. It uses the same checkpoint and 32-image generation batch as A100. [Model checkpoint](https://huggingface.co/huggingnft/boredapeyachtclub/tree/0155d130b2951e3ed4889e4773d804a5979a8734)

## Inference

With the shared MLU590 image, run from the repository root to generate one image with seed 42.

```sh
bash tianyi/platforms/MLU_590/huggingnft_boredapeyachtclub/run.sh --seed 42 --output-dir /outputs/huggingnft_boredapeyachtclub
```

## Evaluation

The evaluator generates 10,000 images and compares them with 49,859 Nouns avatars on a 256×256 canvas. The reference avatars are resized from the frozen 32×32 collection with nearest-neighbour interpolation. The archived MLU590 run recorded **FID 375.0200** and **KID 0.506285 ± 0.004150**. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_boredapeyachtclub
```
