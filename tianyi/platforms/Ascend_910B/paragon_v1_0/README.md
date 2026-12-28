# Paragon v1.0 on Ascend 910B

The runner downloads [Paragon v1.0](https://huggingface.co/SG161222/Paragon_V1.0) and renders a 512 × 512 image in 30 Euler ancestral steps.

```bash
bash tianyi/platforms/Ascend_910B/paragon_v1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model paragon_v1_0
```
