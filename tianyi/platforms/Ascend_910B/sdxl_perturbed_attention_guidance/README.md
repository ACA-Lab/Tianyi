# SDXL Perturbed Attention Guidance on Ascend 910B

Generate a 1024 × 1024 image with [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [original PAG pipeline](https://huggingface.co/multimodalart/sdxl_perturbed_attention_guidance). Guidance applies to the U-Net mid-block for 25 steps.

```bash
bash tianyi/platforms/Ascend_910B/sdxl_perturbed_attention_guidance/run.sh --prompt 'a wooden bench in a snowy park' --seed 42 --output /outputs/sdxl_perturbed_attention_guidance.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxl_perturbed_attention_guidance
```
