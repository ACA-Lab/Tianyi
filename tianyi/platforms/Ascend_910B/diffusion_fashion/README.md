# Diffusion Fashion on Ascend 910B

Generate a 512 × 512 image with [Diffusion Fashion](https://huggingface.co/MohamedRashad/diffusion_fashion) in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/diffusion_fashion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/diffusion_fashion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model diffusion_fashion
```
