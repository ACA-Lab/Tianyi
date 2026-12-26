# HLL-5b on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/CluelessC/hll-test) and [A100 settings](../../../models/hll_5b/config.json).

```bash
bash tianyi/platforms/Ascend_910B/hll_5b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hll_5b/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model hll_5b
```
