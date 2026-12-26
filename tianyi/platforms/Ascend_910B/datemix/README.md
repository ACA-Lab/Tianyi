# DateMix on A100 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Hemlok/DateMix) and [A100 settings](../../../models/datemix/config.json).

```bash
bash tianyi/platforms/Ascend_910B/datemix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/datemix/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model datemix
```
