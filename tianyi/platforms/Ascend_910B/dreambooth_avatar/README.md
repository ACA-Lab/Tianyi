# DreamBooth Avatar on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/lambda/dreambooth-avatar) and [A100 settings](../../../models/dreambooth_avatar/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dreambooth_avatar/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dreambooth_avatar/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dreambooth_avatar
```
