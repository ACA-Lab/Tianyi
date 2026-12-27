# Playground v2 512px Base on Ascend 910B

Use [Playground v2 512px Base](https://huggingface.co/playgroundai/playground-v2-512px-base) with the [A100 settings](../../../models/playground_v2_512px_base/config.json).

```bash
bash tianyi/platforms/Ascend_910B/playground_v2_512px_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/playground_v2_512px_base/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model playground_v2_512px_base
```
