# BPModel

[BPModel](https://huggingface.co/Crosstyan/BPModel/tree/2894eb5f8eb98a4d3283806478de0c648ffb6c38) is a Stable Diffusion checkpoint for anime illustrations. It uses the bundled VAE in FP32 with 25 PNDM steps, guidance 7.5 and 512 × 512 output. Diffusers uses `clip_skip=1` to select the penultimate CLIP layer, which the author calls Clip skip 2.

## Inference

```bash
bash tianyi/models/bp_model/run.sh --prompt 'a mountain village in early spring' --seed 42 --output /outputs/bp_model/sample.png
```

## GenEval

The [100-prompt evaluation](../../../evaluation/geneval/README.md) scored **0.61250** on A100 with the [settings above](config.json).

```bash
python3 evaluation/geneval/evaluate.py --model bp_model
```
