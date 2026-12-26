# DALL-E 3 XL LoRA on Ascend 910B

Use the [base model](https://huggingface.co/RunDiffusion/Juggernaut-XL-v5) and [LoRA](https://huggingface.co/ehristoforu/dalle-3-xl) with the [A100 settings](../../../models/dalle_3_xl_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dalle_3_xl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_3_xl_lora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dalle_3_xl_lora
```
