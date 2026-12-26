# FLUX.1 Lite 8B Alpha on Ascend 910B

Use the [checkpoint](https://huggingface.co/Freepik/flux.1-lite-8B-alpha) with the [A100 settings](../../../models/flux_lite_8b_alpha/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_lite_8b_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lite_8b_alpha/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_lite_8b_alpha
```
