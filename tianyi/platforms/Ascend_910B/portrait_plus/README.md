# Portrait+ on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/wavymulder/portraitplus/tree/edc3dc5233916dd716d1413dc2f8d427cb4f3e69) and [A100 settings](../../../models/portrait_plus/config.json).

```bash
bash tianyi/platforms/Ascend_910B/portrait_plus/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.55625**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model portrait_plus
```
