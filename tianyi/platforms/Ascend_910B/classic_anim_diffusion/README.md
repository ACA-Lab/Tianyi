# Classic Animation Diffusion on Ascend 910B

Generate a 512 × 512 image with [Classic Animation Diffusion](https://huggingface.co/nitrosocke/classic-anim-diffusion) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/classic_anim_diffusion/run.sh --prompt 'a castle on a hill' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model classic_anim_diffusion
```
