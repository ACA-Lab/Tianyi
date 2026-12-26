# SteadyDancer Q6_K on MLU590

[SteadyDancer](https://huggingface.co/MCG-NJU/SteadyDancer-GGUF/tree/1dca5b5ff360d7d44f565839eb0910d6b83fb902) animates a reference image using a pose video. The Q6_K workflow runs 40 UniPC steps at 480 × 832 with guidance 5.

## Inference

The bundled request uses 33 pose frames and writes `outputs/steadydancer_gguf-sample.mp4`.

Example inputs · [sample-request.jsonl](../../../models/steadydancer_gguf/sample-request.jsonl) · [full-person.jpg](../../../models/steadydancer_gguf/full-person.jpg) · [dancer-pose.mp4](../../../models/steadydancer_gguf/dancer-pose.mp4)

```bash
tianyi/platforms/MLU_590/steadydancer_gguf/run.sh \
  --requests /workspace/tianyi/models/steadydancer_gguf/sample-request.jsonl
```

## Evaluation

The [X-Dance evaluation](../../../../evaluation/steadydancer_xdance/README.md) uses 15 reference and pose pairs with seeds 42–56. The tenth pose clip supplies 77 frames. The other clips supply 81 each.

```bash
python3 evaluation/steadydancer_xdance/evaluate_MLU590.py --model steadydancer_gguf
```

The mean over nine VBench-I2V dimensions was 0.851271 on MLU590 and 0.852386 on A100. X-Dance has no camera motion labels, so that dimension is excluded.
