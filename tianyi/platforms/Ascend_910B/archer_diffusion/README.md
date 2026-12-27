# Archer Diffusion on Ascend 910B

Generate a 512 × 512 image with [Archer Diffusion](https://huggingface.co/nitrosocke/archer-diffusion) and 50 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/archer_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/archer_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model archer_diffusion
```
