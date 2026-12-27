# NVIDIA Qwen-Image-Flash on Ascend 910B

The runner downloads [Qwen-Image-Flash](https://huggingface.co/nvidia/Qwen-Image-Flash) and generates a 1024 × 1024 image in four steps.

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_flash/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate on the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_image_flash
```
