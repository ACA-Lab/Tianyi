# Unsloth Z-Image Q8_0 on Ascend 910B

The [workflow](../../../models/unsloth_z_image_q8/workflow.json) downloads the [Q8_0 transformer](https://huggingface.co/unsloth/Z-Image-GGUF), [Qwen3-4B](https://huggingface.co/Comfy-Org/Z-Image) and [VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). It runs 50 Euler steps at 1024 × 1024 with CFG 4.

```sh
bash tianyi/platforms/Ascend_910B/unsloth_z_image_q8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model unsloth_z_image_q8
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B scored **0.96875** and A100 scored **0.9625**.
