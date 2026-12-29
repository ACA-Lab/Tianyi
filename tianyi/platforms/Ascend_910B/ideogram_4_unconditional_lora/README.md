# Ideogram 4 Unconditional LoRA on Ascend 910B

Accept the [Ideogram 4 FP8 terms](https://huggingface.co/ideogram-ai/ideogram-4-fp8/tree/ee79a7237b519f1402ceacf952f30c8a31ec5073) and sign in on the host with `hf auth login`. The first run downloads the base model and the [rank-16 LoRA](https://huggingface.co/ostris/ideogram_4_unconditional_lora/tree/f56068df89a06d6ab4668cd39f1aab45dcb300b6). Only the unconditional branch uses the adapter.

```bash
bash tianyi/platforms/Ascend_910B/ideogram_4_unconditional_lora/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/) scored **0.3375** on both 910B and A100 across 100 prompts at 512 × 512, with 50 steps and guidance 7.5.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ideogram_4_unconditional_lora
```

Ideogram 4 is provided under the [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4/blob/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2/model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL). All rights reserved. Copyright © Ideogram, Inc.
