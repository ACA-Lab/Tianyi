# StableDiffusionVN FLUX Dev v1 on MLU590

[FLUX Dev v1](https://huggingface.co/StableDiffusionVN/Flux/tree/73676cc30fb036cb8d2d88d4b309175a62563b39) is an all-in-one text-to-image checkpoint. The shared ComfyUI graph uses the same text conditioning for both branches, CFG 1 and 20 Euler steps with the simple schedule at 512 × 512.

## Inference

Run from the repository root. The launcher downloads the pinned checkpoint and writes the example to `outputs/bench.png`.

```bash
tianyi/platforms/MLU_590/sdvn_flux_dev_v1/run.sh \
    --prompt 'A photo of a bench.' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sdvn_flux_dev_v1
```

Both platforms scored 0.86875 over the same 100 GenEval prompts.
