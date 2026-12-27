# Redshift Diffusion on Ascend 910B

Generate a 512 × 512 image with [Redshift Diffusion](https://huggingface.co/nitrosocke/redshift-diffusion) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/redshift_diffusion/run.sh --prompt 'a castle on a hill' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model redshift_diffusion
```
