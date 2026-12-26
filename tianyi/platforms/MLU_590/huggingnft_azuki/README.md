# HuggingNFT Azuki on MLU590

Azuki is a Lightweight GAN that generates 256×256 avatars from normal noise. This port uses the same HuggingNFT checkpoint and 32-image batch as A100, with one accelerator seed per image. [Model checkpoint](https://huggingface.co/huggingnft/azuki/tree/12cbc9a910eb7e68a2cc441014b18d8687c6c213)

## Inference

With the shared MLU590 image, run from the repository root to save one image with seed 42.

```sh
bash tianyi/platforms/MLU_590/huggingnft_azuki/run.sh --seed 42 --output-dir /outputs/huggingnft_azuki
```

## Evaluation

The evaluator generates 10,000 images and compares them with the 49,859-image CC0 Nouns collection on a 32×32 canvas. The archived MLU590 run recorded **FID 231.9245** and **KID 0.257087 ± 0.002717**. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_azuki
```
