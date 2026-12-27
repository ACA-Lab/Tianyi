# Nucleus-Image on Ascend 910B

The runner downloads [Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image) and generates a 1024 × 1024 image in 50 Euler steps.

```bash
tianyi/platforms/Ascend_910B/nucleus_image/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/nucleus_image/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nucleus_image
```
