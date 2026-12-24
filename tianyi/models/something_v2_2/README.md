# SomethingV2.2

[SomethingV2.2](https://huggingface.co/NoCrypt/SomethingV2_2) is an anime
checkpoint for Stable Diffusion 1.5. It uses DPM++ 2M Karras and the
[EasyNegative embedding](https://huggingface.co/datasets/gsdf/EasyNegative).
The first pass takes 20 steps at 456 × 592 with guidance 7. The second
refines the enlarged latents for 12 steps and produces a 752 × 976 image.

## Inference

Run from the repository root with the [Docker image](../../../dockerfiles/README.md).
The first run downloads the files pinned in [config.json](config.json).

```bash
bash tianyi/models/something_v2_2/run.sh --prompt 'a girl in a raincoat at a train station' --seed 42 --output /outputs/something_v2_2.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The A100 generates the images. The CPU scores them
in the `a100-cu117` image. Rebuild it once to enable CPU scoring.

```bash
python3 evaluation/geneval/evaluate.py --model something_v2_2
```
