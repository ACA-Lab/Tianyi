# HunyuanVideo on MetaX C500

[HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) generates video from a text prompt. The [A100 loader](../../../models/hunyuan_video.py) keeps the transformer in BF16 and both text encoders and the VAE in FP16. It uses tiled VAE decoding and offloads model components to CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint. The [sampling settings](../../../models/hunyuan_video_diffusers/config.json) use 30 FlowMatch Euler steps and guidance 6 to generate 61 frames at 512 × 320 and 15 fps.

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video_diffusers/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one clip per prompt with CPU seeds 42–56. The CPU evaluator scores all 15 clips and averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_diffusers
```
