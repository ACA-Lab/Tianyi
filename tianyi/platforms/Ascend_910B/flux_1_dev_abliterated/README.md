# FLUX.1-dev Abliterated on Ascend 910B

Use the [checkpoint](https://huggingface.co/aoxo/flux.1dev-abliterated) with the [A100 settings](../../../models/flux_1_dev_abliterated/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_1_dev_abliterated/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_dev_abliterated/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_1_dev_abliterated
```
