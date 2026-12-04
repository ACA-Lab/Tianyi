# Lynx Full identity preservation

The evaluation uses 15 VBench-I2V conditions from the single-human category. It follows the original subset in source order, selecting adult-labeled prompts with a detectable face. Positions 0–1 use one A100 with CPU offload. Positions 2–14 use two A100s.

```bash
GPU_ID=0,1 python3 -m evaluation.lynx_identity.evaluate
```

The score averages ArcFace cosine similarity on frames 0, 8, and 16 for each clip, then averages the clip means. Missing faces score zero. The archived run scored **0.7567184233003191** with detections on all 45 scored frames. It measures identity preservation on the selected clips. Training overlap is unknown.

[VBench-I2V](https://github.com/Vchitect/VBench) · [Lynx weights](https://huggingface.co/ByteDance/lynx)
