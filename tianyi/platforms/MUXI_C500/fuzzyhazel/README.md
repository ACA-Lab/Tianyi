# FuzzyHazel on MetaX C500

FuzzyHazel generates anime-style images from text. The shared ComfyUI
workflow samples at 768 × 512 for 28 steps, then upsamples the latent to
1152 × 768 and samples for 14 steps at denoise 0.6. Both passes use DPM++ 2M
with the Karras schedule, guidance 7 and the same CPU seed. Both platforms
use CLIP skip 2, FP16 denoising and text encoding, and a BF16 VAE.
[Model weights](https://huggingface.co/Lucetepolis/FuzzyHazel/tree/450a24bad773672b92943d805ac2c8e30a4684b6) ·
[EasyNegative embedding](https://huggingface.co/datasets/gsdf/EasyNegative/tree/60067b257337df8d7879142d870944fe4c6ab20d)

Run from the repository root with the shared C500 image. The first run
downloads the checkpoint and embedding.

```sh
bash tianyi/platforms/MUXI_C500/fuzzyhazel/run.sh \
  --prompt 'an anime illustration of a train at dusk' --seed 42 \
  --output /outputs/fuzzyhazel.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.61875 on A100 and 0.60000 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fuzzyhazel
```
