# Boreal Qwen-Image on Ascend 910B

The runner downloads the [base model](https://huggingface.co/Qwen/Qwen-Image) and [LoRA weights](https://huggingface.co/kudzueye/boreal-qwen-image).

```bash
bash tianyi/platforms/Ascend_910B/boreal_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model boreal_qwen_image
```
