# Manojb Stable Diffusion 2.1 Base on Ascend 910B

The [ComfyUI workflow](../../../models/manojb_sd21_base/workflow.json) uses the [EMA checkpoint](https://huggingface.co/Manojb/stable-diffusion-2-1-base) and 50 Euler steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/manojb_sd21_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/manojb_sd21_base/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model manojb_sd21_base
```
