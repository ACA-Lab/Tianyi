# Neta Lumina v1.0 on Ascend 910B

The runner downloads the [weights](https://huggingface.co/neta-art/Neta-Lumina) and generates a 1024 × 1024 image in 30 steps.

```bash
bash tianyi/platforms/Ascend_910B/neta_lumina_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/neta_lumina_v1/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model neta_lumina_v1
```
