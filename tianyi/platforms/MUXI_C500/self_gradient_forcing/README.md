# Self Gradient Forcing on MetaX C500

Self Gradient Forcing generates long videos one latent frame at a time. The [A100 settings](../../../models/self_gradient_forcing/config.json) use the framewise EMA weights, BF16 and a four-step schedule. The attention cache holds 21 frames and keeps the first four. Each prompt produces 3,849 frames at 832 × 480 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the [EMA checkpoint](https://huggingface.co/JunhaoZhuang/Self_Gradient_Forcing) and [Wan2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The C500 decoder avoids extra copies of the full video.

```sh
bash tianyi/platforms/MUXI_C500/self_gradient_forcing/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 full-length clips with seeds 42 through 56. The CPU scorer processes background features one frame at a time.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model self_gradient_forcing
```
