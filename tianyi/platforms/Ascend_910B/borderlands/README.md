# Borderlands on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/PublicPrompts/borderlands) and [A100 settings](../../../models/borderlands/config.json).

```bash
bash tianyi/platforms/Ascend_910B/borderlands/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/borderlands/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model borderlands
```
