# Guohua Diffusion on Ascend 910B

Generate a 512 × 512 image with [Guohua Diffusion](https://huggingface.co/Langboat/Guohua-Diffusion).

```bash
bash tianyi/platforms/Ascend_910B/guohua_diffusion/run.sh --prompt 'Traditional ink painting of mountains and a fisherman at dawn' --seed 42 --output /outputs/guohua_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model guohua_diffusion
```
