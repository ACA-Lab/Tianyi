# AniReal

Generate an image with the archived FP16 Stable Diffusion pipeline.

```bash
bash tianyi/models/anireal/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anireal/bench.png
```

The A100 run used `AniReal.safetensors`, 50 steps of `DDIMScheduler`, guidance scale 7.5 and a CPU random generator. The VAE comes from the main checkpoint. [Checkpoint](https://huggingface.co/Hosioka/AniReal/tree/b74692c284ae0fb87e68e0100f1dc8eb6b156f1f) · [Generation settings](config.json)

Run the complete 100-prompt evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model anireal
```

The archived evaluation passed 80/80 single-object prompts and 9/20 two-object prompts. The mean category accuracy was **0.725**. [GenEval protocol](../../../evaluation/geneval/README.md)
