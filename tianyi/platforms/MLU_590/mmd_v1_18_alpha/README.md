# MMD V1-18 Model Merge Alpha on MLU590

[ShinCore's MMD V1-18](https://huggingface.co/ShinCore/MMDv1-18/tree/b59fdc373d2d125b371e376ff6039c75d9dd083c) is a Stable Diffusion checkpoint for anime illustrations. The [A100 configuration](../../../models/mmd_v1_18_alpha/config.json) selects the full Model Merge Alpha checkpoint, 30 DPM-Solver++ steps with Karras sigmas, guidance 7 and CLIP skip 1.

## Inference

The first run downloads the checkpoint from Hugging Face and the SD 1.5 configuration from ModelScope. Both platforms run the first UNet convolution in FP32 with TF32 disabled. The initial noise uses the [shared A100 tables](../chronoedit_14b/README.md).

```sh
bash tianyi/platforms/MLU_590/mmd_v1_18_alpha/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/mmd_v1_18_alpha/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images at 512 × 512 with seeds 42–141. Both platforms scored **0.46250**, with 70/80 single-object and 1/20 two-object matches.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mmd_v1_18_alpha
```
