# ControlNet Union ProMax on MLU590

ControlNet Union ProMax guides SDXL with a depth map. The MLU entry uses the same FP16 SDXL checkpoint, Euler scheduler and four-image batch as A100. It downloads the ControlNet weights from Hugging Face and the SDXL base from ModelScope.

## Inference

Example input · [room-depth-control.png](../../../models/controlnet_union_promax/room-depth-control.png)

```bash
bash tianyi/platforms/MLU_590/controlnet_union_promax/run.sh \
  --image /workspace/tianyi/models/controlnet_union_promax/room-depth-control.png \
  --prompt 'A sunlit room with oak floors.' \
  --output /outputs/union
```

## Evaluation

```bash
python3 evaluation/multigen_depth/evaluate_MLU590.py --model controlnet_union_promax
```

The evaluator downloads 50 MultiGen depth rows and generates four images per row. DPT Large predicts their depth on MLU590 and the shared scorer compares it with the input depth map.
