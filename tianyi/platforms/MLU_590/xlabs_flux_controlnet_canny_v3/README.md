# XLabs FLUX ControlNet Canny v3 on MLU590

Canny v3 uses edges from a reference photograph to guide FLUX.1-dev.
The XLabs annotator applies Canny thresholds of 100 and 200 and resizes
the edge map to 512 × 512.

## Inference

The first run downloads the [FLUX.1-dev components](../../../models/xlabs_controlnet/base.json)
from ModelScope and the [ControlNet weights](https://huggingface.co/XLabs-AI/flux-controlnet-canny-v3/tree/89efcb0f8e15c8d0d0912d93a4ff313e20db5eb6)
from Hugging Face.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_canny_v3/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/xlabs_flux_controlnet_canny_v3/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_canny_v3/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/xlabs_flux_controlnet_canny_v3/bench.png
```

The [shared sampler](../../../models/xlabs_flux_controlnet_canny_v3/config.json)
runs 12 steps at 512 × 512 with guidance 4, control weight 0.8 and true CFG 3.
The MLU adapter uses Philox to approximate the initial CUDA noise and
computes rotary position frequencies on the CPU.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_controlnet_canny_v3
```

[GenEval](../../../../evaluation/geneval/README.md) pairs 100 prompts with
[93 COCO photos and seven composites](../../../../evaluation/geneval/coco_val2014.jsonl).
The CPU scorer averaged 72/80 single-object and 11/20 two-object matches.
MLU590 scored **0.72500** and A100 **0.70625**.
