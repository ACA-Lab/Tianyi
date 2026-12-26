# DreamShaper 8 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Lykon/dreamshaper-8) and [A100 settings](../../../models/dreamshaper_8/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dreamshaper_8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamshaper_8/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreamshaper_8
```
