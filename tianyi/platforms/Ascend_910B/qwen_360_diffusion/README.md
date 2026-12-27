# Qwen 360 Diffusion on Ascend 910B

Generate a 1024 × 512 panorama with [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) and the [360° LoRA](https://huggingface.co/ProGamerGov/qwen-360-diffusion).

```bash
bash tianyi/platforms/Ascend_910B/qwen_360_diffusion/run.sh --prompt 'a mountain lake at sunrise' --seed 42 --output /outputs/panorama.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_360_diffusion
```
