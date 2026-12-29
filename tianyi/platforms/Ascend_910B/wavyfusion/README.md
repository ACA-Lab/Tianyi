# WavyFusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/wavymulder/wavyfusion/tree/32abe8d6dd1f6eede50f76cbd9487037edbd7c08) and [A100 settings](../../../models/wavyfusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/wavyfusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.70**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model wavyfusion
```
