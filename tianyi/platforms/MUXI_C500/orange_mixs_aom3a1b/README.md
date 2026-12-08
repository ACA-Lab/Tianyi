# OrangeMixs AOM3A1B on MetaX C500

AOM3A1B generates anime-style images from text. The ComfyUI workflow uses
CLIP skip 2, 28 DPM++ 2M steps with the Karras schedule, guidance 8 and
CPU-seeded noise at 512 × 512. Both platforms use FP16 denoising and text
encoding and a BF16 VAE. The first run downloads the pinned checkpoint.
[Model weights](https://huggingface.co/WarriorMama777/OrangeMixs/tree/ec9df50045e9687fd7ea8116db84c4ad5c4a4358)

Run inference from the repository root with the shared MUXI C500 image.

```sh
bash tianyi/platforms/MUXI_C500/orange_mixs_aom3a1b/run.sh \
  --prompt 'an anime illustration of a train at dusk' --seed 42 \
  --output /outputs/orangemix.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. The mean
category accuracy was 0.57500 on A100 and 0.58125 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model orange_mixs_aom3a1b
```
