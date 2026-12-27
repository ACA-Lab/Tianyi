# 360 Diffusion LoRA on Ascend 910B

The runner downloads [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the [360 Diffusion adapter](https://huggingface.co/ProGamerGov/360-Diffusion-LoRA-sd-v1-5).

```bash
bash tianyi/platforms/Ascend_910B/panorama_360_diffusion_lora/run.sh --prompt 'A pine forest around a lake at dawn' --seed 42 --output /outputs/lake.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model panorama_360_diffusion_lora
```
