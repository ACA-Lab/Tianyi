# Ideogram 4 Arcane Style LoRA on Ascend 910B

Accept the [FP8 model terms](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) and sign in on the host with `hf auth login`. The first run downloads the base and the [Arcane Style LoRA](https://huggingface.co/DeverStyle/Ideogram-4.0-Loras/tree/54c5d62741ff58faa0a2e6b107c6a71ff272d617).

```bash
bash tianyi/platforms/Ascend_910B/ideogram_4_arcane_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/) scored **0.1125** on both 910B and A100. All 100 prompts ran unchanged at 512 × 512 with 12 steps and guidance 7.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ideogram_4_arcane_lora
```

Ideogram 4 is provided under the [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL). All rights reserved. Copyright © Ideogram, Inc.
