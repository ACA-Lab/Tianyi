# Krea Realtime Video on MetaX C500

[Krea Realtime Video](https://huggingface.co/krea/krea-realtime-video) generates a clip in nine consecutive blocks. Each block runs six denoising steps with the same CPU generator. C500 uses PyTorch SDPA for the context block and keeps the [A100 configuration](../../../models/krea_realtime_video/config.json), including BF16 for the transformer and text encoder and FP16 for the VAE.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the Krea transformer and [Wan conditioning components](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers). The output has 105 frames at 832 × 480 and 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/krea_realtime_video/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and averages the scores across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model krea_realtime_video
```
