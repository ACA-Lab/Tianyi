# FLUX Fusion DS FP8 on MLU590

[FLUX Fusion DS](https://huggingface.co/Anibaaal/Flux-Fusion-DS-merge-gguf-nf4-fp4-fp8-fp16)
is a text-to-image model. The [shared loader](../../../models/flux_fusion_ds_v0_fp8/infer.py)
downloads the FP8 checkpoint from Hugging Face and the FLUX.1-dev
configuration, tokenizers and T5 weights from ModelScope.

## Inference

The MLU generates a 1536 × 1536 image in eight steps. Both text encoders
and the transformer run in FP16. The VAE decodes in FP32. Attention splits
the queries into blocks of 512 and uses all keys for each block.

```bash
bash tianyi/platforms/MLU_590/flux_fusion_ds_v0_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) scores one image for
each of the first 100 prompts, using seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_fusion_ds_v0_fp8
```
