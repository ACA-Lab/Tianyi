# Juggernaut Z-Image V1 on Ascend 910B

The [workflow](../../../models/juggernaut_z_image/workflow.json) renders 1024 × 1024 images in 35 steps. It downloads [Juggernaut V1](https://huggingface.co/RunDiffusion/Juggernaut-Z-Image) and the [Qwen 3 text encoder and VAE](https://huggingface.co/Comfy-Org/Z-Image) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/juggernaut_z_image/run.sh --prompt 'a red bicycle beside a stone wall' --seed 42 --output /outputs/juggernaut_z_image/bicycle.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model juggernaut_z_image
```
