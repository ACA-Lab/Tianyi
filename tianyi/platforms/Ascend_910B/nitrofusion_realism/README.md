# NitroSD-Realism on Ascend 910B

Generate a 1024 × 1024 image in one shifted LCM step with [NitroFusion](https://huggingface.co/ChenDY/NitroFusion) and [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).

```bash
bash tianyi/platforms/Ascend_910B/nitrofusion_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nitrofusion_realism/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nitrofusion_realism
```
