# Qwen Image Realism LoRA on Ascend 910B

The runner downloads the [base model](https://huggingface.co/Qwen/Qwen-Image) and [LoRA weights](https://huggingface.co/flymy-ai/qwen-image-realism-lora).

```bash
bash tianyi/platforms/Ascend_910B/qwen_image_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_image_realism
```
