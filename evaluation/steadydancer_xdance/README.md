# SteadyDancer Q6_K on X-Dance

The evaluation uses 15 cross-source pairs from the authors' X-Dance release. It pairs distinct references across five categories with the published pose clips and prompts. Cases use seeds 42–56 and 81 frames, except position 9, whose source pose supplies 77 frames.

```bash
GPU_ID=0 python3 -m evaluation.steadydancer_xdance.evaluate
```

The archived run scored **0.8523861350030817**, the unweighted mean of nine VBench-I2V dimensions. Each dimension includes all 15 videos. X-Dance provides no VBench camera-motion labels, so the aggregate omits that dimension. The workflow uses the same released pose in both conditioning branches. Training overlap is unknown.

[X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance) · [VBench](https://github.com/Vchitect/VBench)

## MetaX C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/steadydancer_gguf/README.md)
decodes the published poses and encodes the output with FFmpeg 7.0.2.
The evaluation keeps the A100 fixture list, frame counts and scoring dimensions.
With the same scoring environment, the aligned C500 videos scored **0.844912**
and the A100 reference scored **0.852361**.

```sh
python3 -m evaluation.steadydancer_xdance.evaluate_MUXIC500
```
