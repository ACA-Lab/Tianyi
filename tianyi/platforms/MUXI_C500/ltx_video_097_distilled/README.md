# LTX-Video 0.9.7 Distilled on MetaX C500

[LTX-Video 0.9.7 Distilled](https://huggingface.co/Lightricks/LTX-Video-0.9.7-distilled) (M001116) generates 121 frames from text. The [A100 configuration](../../../models/ltx_video_097_distilled/config.json) uses seven steps at 448 × 320 and guidance 1. The [spatial upscaler](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) doubles the latent resolution. Refinement uses a 10-step schedule with denoising strength 0.3. Both passes start from the same CPU seed.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) on a host with AVX-512F and AVX-512DQ. This run uses grouped CPU accumulation for T5's non-padding tokens and the first denoising step's input projection. Both return BF16 values to the pipeline.

Set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads both checkpoints from Hugging Face. The output is 704 × 512 at 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_097_distilled/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) to generate and score all 15 clips with seeds 42–56.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_097_distilled
```
