# LiveArcaMix on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/0RisingStar0/LiveArcaMix) and [A100 settings](../../../models/live_arca_mix/config.json).

```bash
bash tianyi/platforms/Ascend_910B/live_arca_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/live_arca_mix/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model live_arca_mix
```
