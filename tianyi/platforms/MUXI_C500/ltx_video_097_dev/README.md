# LTX-Video 0.9.7 Dev on MetaX C500

[LTX-Video 0.9.7 Dev](https://huggingface.co/Lightricks/LTX-Video-0.9.7-dev) (M001115) generates video from text in two passes. The [shared BF16 pipeline](../../../models/ltx_spatial_upsample.py) runs 30 steps at 448 × 320, doubles the latent resolution with the [spatial upscaler](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7) and refines at 896 × 640. Both passes start from the same CPU seed. The second pass sets 10 steps and denoising strength 0.4, so the progress bar shows four steps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads both checkpoints from Hugging Face and writes a 121-frame video at 704 × 512 and 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_097_dev/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates each clip in a separate process with seeds 42–56, then scores all 15 clips together on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_097_dev
```
