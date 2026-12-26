# Ziyaad30 Pyramid-Flow SD3 on MetaX C500

[Ziyaad30 Pyramid-Flow SD3](https://huggingface.co/Ziyaad30/Pyramid-Flow-sd3/tree/f5b42aacaee5aed51b2e908bd2cf79df029a4ca8) generates 121 frames at 640 × 384 and 24 fps from a prompt. The [A100 configuration](../../../models/ziyaad_pyramid_flow_sd3/config.json) uses 20 steps per stage for the first frame and 10 for the remaining frames, with guidance scales of 7 and 5. Both platforms use BF16, sequential CPU offload and tiled VAE decoding.

## Inference

Use the shared C500 image on a host with AVX-512F and AVX-512DQ for the patch projection. The initial noise uses the same rounding table as [Pyramid-Flow SD3](../pyramid_flow_sd3/README.md). If you need a copy, run this once on an A100 host.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Place `outputs/a100-trig.npz` in the C500 repository's `outputs/` directory. Select an allocated render node and run from the repository root. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ziyaad_pyramid_flow_sd3/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

Run [VBench](../../../../evaluation/vbench_t2v/README.md) with the same table to generate and score all 15 clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ziyaad_pyramid_flow_sd3
```
