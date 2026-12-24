# Silicon29

[Silicon29](https://huggingface.co/Xynon/SD-Silicon) is an SD
1.5 merge with a WD 1.3 VAE. DPM++ 2M runs for 42 steps
at 512 × 512 with guidance 13. A second pass refines the enlarged latents
for another 42 steps at strength 0.5, giving a 1024 × 1024 image.

## Inference

Run from the repository root with the [Docker image](../../../dockerfiles/README.md).
The first run downloads the files pinned in [config.json](config.json).

```bash
bash tianyi/models/silicon29/run.sh --prompt 'a portrait of a violinist in a sunlit studio' --seed 42 --output /outputs/silicon29.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The A100 generates the images. The CPU scores them
in the `a100-cu117` image. Rebuild it once to enable CPU scoring.

```bash
python3 evaluation/geneval/evaluate.py --model silicon29
```
