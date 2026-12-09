# AnyFlow FAR Wan 1.3B on MetaX C500

AnyFlow FAR is a distilled Wan text-to-video model. C500 uses the same public
checkpoint as A100 and runs the text encoder on the CPU in BF16. The
transformer and VAE run in FP32. The sampler uses four FlowMap steps, guidance
1, and a GPU seed generator to produce 81 frames at 832 × 480 and 16 fps.
[Checkpoint](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers/tree/915af337434035df8545797ecc910d79fa78cf29)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/anyflow_far_wan_13b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/anyflow.mp4
```

The same 15 prompts and seeds are used for VBench on A100 and C500. The C500
acceptance mean across 16 dimensions was **0.704708**.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model anyflow_far_wan_13b
```
