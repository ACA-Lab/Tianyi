# Midjourney v6 LoRA on Ascend 910B

Generate a 512 × 512 image with [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the [Midjourney v6 LoRA](https://huggingface.co/Kvikontent/midjourney-v6).

```bash
bash tianyi/platforms/Ascend_910B/midjourney_v6_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_v6_lora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model midjourney_v6_lora
```
