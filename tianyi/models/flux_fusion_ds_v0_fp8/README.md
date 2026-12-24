# FLUX Fusion DS FP8

[FLUX Fusion DS](https://huggingface.co/Anibaaal/Flux-Fusion-DS-merge-gguf-nf4-fp4-fp8-fp16)
generates images from text in eight steps. The runner downloads the FP8
checkpoint from Hugging Face and the FLUX.1-dev configuration, tokenizers
and T5 weights from ModelScope.

## Inference

The [settings](config.json) use 1536 × 1536 pixels and a CPU seed.
The text encoders and transformer run in FP16, and the VAE decodes in
FP32. On a 40 GiB A100, idle components move to host memory between stages.

```bash
bash tianyi/models/flux_fusion_ds_v0_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

The first 100 prompts use seeds 42–141. [GenEval](../../../evaluation/geneval/README.md)
reports the mean of single-object and two-object accuracy.

```bash
python3 evaluation/geneval/evaluate.py --model flux_fusion_ds_v0_fp8
```
