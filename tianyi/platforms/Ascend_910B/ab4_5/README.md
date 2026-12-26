# AB4.5 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/aioe/AB4.5_AC0.2) and [A100 settings](../../../models/ab4_5/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ab4_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ab4_5/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ab4_5
```
