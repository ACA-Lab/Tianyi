# CogView4 6B on Ascend 910B

Generate a 1024 × 1024 image with the [Hugging Face checkpoint](https://huggingface.co/zai-org/CogView4-6B) and [A100 settings](../../../models/cogview4_6b/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cogview4_6b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cogview4_6b/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cogview4_6b
```
