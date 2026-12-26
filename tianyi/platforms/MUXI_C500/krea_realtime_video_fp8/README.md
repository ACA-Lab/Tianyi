# Krea Realtime Video FP8 on MetaX C500

[Krea Realtime Video](https://github.com/krea-ai/realtime-video) generates
video in short blocks. The runner downloads the [FP8 checkpoint](https://huggingface.co/6chan/krea-realtime-video-fp8)
and Wan components from Hugging Face. As on A100, it loads the checkpoint
into a BF16 transformer and uses an FP16 VAE.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICES` to the two assigned render nodes separated by a
comma. Each card holds 20 of the 40 transformer blocks.

```sh
bash tianyi/platforms/MUXI_C500/krea_realtime_video_fp8/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/sample.mp4
```

The [A100 settings](../../../models/krea_realtime_video_fp8/config.json)
use nine blocks, five denoising steps and a three-frame KV cache.
The runner checks all 102 frames before saving the 832 × 480 clip at 24 fps.

## Evaluation

VBench T2V averages 16 scores across 15 clips with seeds 42–56.
For the [paired A100 comparison](../../../../evaluation/vbench_t2v/MUXI_C500.md#krea-realtime-video-fp8-on-metax-c500),
both runs use the revised sailing prompt at seed 52.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model krea_realtime_video_fp8
```

The [upstream license](https://github.com/krea-ai/realtime-video/blob/acf4b7b4e1a3049a0e04782e751d12203334038d/LICENSE.md)
and the [A100 patch](../../../../dockerfiles/krea-a100.patch) apply to the code in the image.
