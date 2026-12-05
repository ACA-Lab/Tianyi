# MoveBench paired-frame PSNR

The evaluator downloads the pinned English MoveBench archive and reads the 15 listed single-object cases. It resizes the first frame and scales trajectory coordinates to 640 × 368, then generates 81 frames per case with seeds 42–56. [MoveBench](https://huggingface.co/datasets/Ruihang/MoveBench) · [Cases](cases.json)

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-wan-move \
  python -m evaluation.movebench_psnr.evaluate --work-dir /outputs/movebench15
```

The scorer resizes the generated frames to 832 × 480 with Pillow and applies the author's PSNR formula to 1,215 ordinally paired frames. It averages frame scores within each clip, then averages the 15 clip means. The archived result was **15.831322416847135 dB** for this subset. To score existing videos under `generated/`, use `a100-cu124-py310-cpu` and pass `--score-only`.
