# FFXIV Cinematic Style v1.1 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/herpritts/FFXIV-Style) and [A100 settings](../../../models/ffxiv_cinematic_style/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ffxiv_cinematic_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ffxiv_cinematic_style/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ffxiv_cinematic_style
```
