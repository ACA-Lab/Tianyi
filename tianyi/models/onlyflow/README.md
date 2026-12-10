# OnlyFlow

Transfer motion from a source clip to a text-guided video on one A100. The launcher downloads the OnlyFlow, AnimateDiff v3, IP-Adapter, Stable Diffusion 1.5, and RAFT checkpoints from their published sources.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [road-motion.mp4](road-motion.mp4)

```bash
GPU_ID=0 bash tianyi/models/onlyflow/run.sh --requests /workspace/tianyi/models/onlyflow/sample-request.jsonl
```

Each JSON line supplies `video`, `prompt`, `seed`, and `output`. OnlyFlow draws 41 source frames across the clip and generates 40 frames at 8 fps.

```bash
GPU_ID=0 python3 -m evaluation.onlyflow_vace.evaluate
```

[Author implementation](https://github.com/obvious-research/OnlyFlow) · [VACE evaluation](../../../evaluation/onlyflow_vace/)
