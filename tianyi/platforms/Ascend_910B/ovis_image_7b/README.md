# Ovis-Image-7B on Ascend 910B

The runner downloads [Ovis-Image-7B](https://huggingface.co/ATH-MaaS/Ovis-Image-7B) and generates a 512 × 512 image in 20 steps.

```bash
bash tianyi/platforms/Ascend_910B/ovis_image_7b/run.sh --prompt "A red bicycle outside a bookstore" --output /outputs/image.png
```

Evaluate the first 100 [GenEval](../../../../evaluation/geneval/) prompts.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ovis_image_7b
```
