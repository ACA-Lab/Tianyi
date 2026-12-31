# Shuttle 3.1 Aesthetic on Ascend 910B

The first run downloads [Shuttle 3.1 Aesthetic](https://huggingface.co/shuttleai/shuttle-3.1-aesthetic) from Hugging Face. The [A100 settings](../../../models/shuttle_31_aesthetic/config.json) use four steps at 1024 × 1024 with guidance 3.5.

```bash
bash tianyi/platforms/Ascend_910B/shuttle_31_aesthetic/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Shuttle scored **0.80625** on the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model shuttle_31_aesthetic
```
