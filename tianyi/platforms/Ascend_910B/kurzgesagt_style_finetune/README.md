# Kurzgesagt Style Finetune on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/questcoast/SD-Kurzgesagt-style-finetune) and [A100 settings](../../../models/kurzgesagt_style_finetune/config.json).

```bash
bash tianyi/platforms/Ascend_910B/kurzgesagt_style_finetune/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kurzgesagt_style_finetune/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model kurzgesagt_style_finetune
```
