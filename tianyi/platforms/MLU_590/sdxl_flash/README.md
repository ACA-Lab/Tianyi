# SDXL Flash on MLU590

SDXL Flash is an SDXL text-to-image model. The MLU590 entry loads the published Diffusers components in FP16 and keeps the pipeline's native VAE upcast for decoding. The GenEval settings match A100 at 512 × 512, DPM-Solver++ singlestep with 50 steps, guidance 7.5 and CPU seeds. [Checkpoint](https://huggingface.co/sd-community/sdxl-flash/tree/e34c99ffd7d7e8da501fef94e7119f65dd8ee542)

## Inference

```sh
tianyi/platforms/MLU_590/sdxl_flash/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_flash
```
