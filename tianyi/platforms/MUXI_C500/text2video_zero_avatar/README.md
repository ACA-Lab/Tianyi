# Text2Video-Zero Avatar on MetaX C500

Text2Video-Zero animates a text prompt with the [Avatar DreamBooth weights](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-avatar). The [A100 settings](../../../models/text2video_zero_avatar/config.json) use FP16, 50 PNDM steps, guidance 7.5 and motion strengths (1, 0). On C500, cross-frame attention computes each block in FP32 and returns FP16 activations.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint. A text prompt alone produces four 512 × 512 frames at 4 fps.

```sh
bash tianyi/platforms/MUXI_C500/text2video_zero_avatar/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with device seeds 42–56 and averages 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model text2video_zero_avatar
```
