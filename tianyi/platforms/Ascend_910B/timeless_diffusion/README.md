# Timeless Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/wavymulder/timeless-diffusion/tree/d0854bb394085c8dec3504a8f85bf69d2e370f40) and [A100 settings](../../../models/timeless_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/timeless_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.56875**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model timeless_diffusion
```
