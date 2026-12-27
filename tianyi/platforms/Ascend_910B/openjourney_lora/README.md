# Openjourney LoRA on Ascend 910B

Generate a 512 × 512 image with [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the [Openjourney LoRA](https://huggingface.co/prompthero/openjourney-lora).

```bash
bash tianyi/platforms/Ascend_910B/openjourney_lora/run.sh --prompt 'An owl perched on a lantern' --seed 42 --output /outputs/owl.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model openjourney_lora
```
