# Nitro Diffusion on Ascend 910B

Generate a 512 × 512 image with [Nitro Diffusion](https://huggingface.co/nitrosocke/Nitro-Diffusion) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/nitro_diffusion/run.sh --prompt 'a castle on a hill' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model nitro_diffusion
```
