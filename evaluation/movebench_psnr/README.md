# MoveBench paired-frame PSNR

The evaluator downloads the pinned English MoveBench archive and reads the 15 listed single-object cases. It resizes the first frame and scales trajectory coordinates to 640 × 368, then generates 81 frames per case with seeds 42–56. [MoveBench](https://huggingface.co/datasets/Ruihang/MoveBench) · [Cases](cases.json)

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-wan-move \
  python -m evaluation.movebench_psnr.evaluate --work-dir /outputs/movebench15
```

The scorer resizes the generated frames to 832 × 480 with Pillow and applies the author's PSNR formula to 1,215 ordinally paired frames. It averages frame scores within each clip, then averages the 15 clip means. The archived result was **15.831322416847135 dB** for this subset. To score existing videos under `generated/`, use `a100-cu124-py310-cpu` and pass `--score-only`.

## MetaX C500

Follow the [Wan-Move setup](../../tianyi/platforms/MUXI_C500/wan_move_14b/README.md)
and run the same 15 cases. The evaluator downloads the English MoveBench
archive, generates the clips on C500 and computes PSNR on the CPU.

```sh
python3 -m evaluation.movebench_psnr.evaluate_MUXIC500
```

The mean was **16.218691 dB** over 1,215 paired frames. This measures pixel
fidelity on the low-resolution subset. To rescore the videos in
`outputs/movebench15_muxic500/generated/`, add `--score-only`.
