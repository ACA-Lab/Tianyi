# DALL-E 3 XL v2 LoRA on Ascend 910B

Use the [base model](https://huggingface.co/fluently/Fluently-XL-v2) and [LoRA](https://huggingface.co/ehristoforu/dalle-3-xl-v2) with the [A100 settings](../../../models/dalle_3_xl_v2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dalle_3_xl_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_3_xl_v2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dalle_3_xl_v2
```
