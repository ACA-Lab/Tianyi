# TemporalDiff on MLU590

[TemporalDiff](https://huggingface.co/CiaraRowles/TemporalDiff/tree/f48c5612d9be1e3867530310e9d5f3e2f38964cd) adds motion to Stable Diffusion 1.5. The [A100 configuration](../../../models/temporal_diff/config.json) produces 16 frames at 512 × 512 and 8 fps, using 30 DDIM steps and guidance 7.5.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The runner downloads the weights from Hugging Face and the pipeline configuration from ModelScope. One MLU590 holds the full FP16 pipeline.

```bash
bash tianyi/platforms/MLU_590/temporal_diff/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/temporal_diff.mp4
```

The checkpoint omits 18 tensors in the middle motion block. Diffusers initializes them when loading the adapter on either platform. The seed controls the initial video noise, so separate launches can still produce different frames.

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates 15 clips and scores them on CPU. The recorded mean across 16 dimensions was **0.549272** on MLU590 and **0.564712** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model temporal_diff
```
