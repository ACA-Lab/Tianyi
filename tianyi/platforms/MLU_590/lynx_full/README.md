# Lynx Full on MLU590

[ByteDance Lynx](https://github.com/bytedance/lynx) uses a portrait and a text prompt to generate a video of the person in the photo. The [Full adapter](https://huggingface.co/ByteDance/lynx) runs on [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers).

## Inference

Run from the repository root. The launcher downloads model and face recognition weights on the first run.

Example inputs · [sample-request.jsonl](../../../models/lynx_full/sample-request.jsonl) · [portrait.jpg](../../../models/lynx_full/portrait.jpg)

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/lynx_full/run.sh \
  --requests /workspace/tianyi/models/lynx_full/sample-request.jsonl
```

The two cards share the transformer. For one MLU590, set `MLU_CARDS=0` to keep inactive blocks in host memory. Both modes use 20 steps and generate 17 frames at 832 × 480 and 16 fps.

## Identity evaluation

```bash
python3 evaluation/lynx_identity/evaluate_MLU590.py --model lynx_full
```

The evaluator runs the first two VBench I2V portraits on one card and the remaining 13 on two cards. It compares each portrait with frames 0, 8 and 16 using ArcFace. A missing face scores zero. The per-clip scores and overall mean are in `outputs/lynx_identity/identity_metrics.json`.
