# MoviiGen 1.1 on MLU590

[MoviiGen 1.1](https://github.com/ZulutionAI/MoviiGen1.1/tree/e9d5998a4425444836a20c282ec96251c0d837c5)
is a 14B text-to-video model built on Wan. The runner downloads the
[checkpoint, T5 encoder and VAE](https://huggingface.co/ZuluVision/MoviiGen1.1/tree/5c6e6177ed7b86432cf499fb3c9cfa1ea1ecfcf2)
from Hugging Face. It shares the [sampling settings](../../../models/moviigen_1_1/config.json)
with the two-card A100 run.

## Inference

One MLU590 encodes the prompts in BF16 before loading the transformer.
Denoising and VAE decoding run on the card. The CPU handles the double-precision
positional calculations and the small linear systems in UniPC.

```bash
bash tianyi/platforms/MLU_590/moviigen_1_1/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/movii.mp4
```

The 12-step sampler uses shift 5 and guidance 5. The result is a 33-frame
video at 480 × 320 and 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model moviigen_1_1
```

The evaluator generates one video for each of the
[15 VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json), using seeds
42–56. It runs the three CLIP dimensions on MLU and the other 13 on CPU.
The 16-dimension mean is in `outputs/moviigen_1_1/vbench-t2v15-mlu590/vbench_metrics.json`.
