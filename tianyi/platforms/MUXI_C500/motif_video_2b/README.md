# Motif-Video 2B on MetaX C500

[Motif-Video 2B](https://huggingface.co/Motif-Technologies/Motif-Video-2B/tree/6748a1f5861a859aca13b30a0c65dd6f9942ca35) generates a 121-frame video from a text prompt. The BF16 pipeline runs on one card and uses 50 FlowMatch Euler steps with adaptive projected guidance at scale 8. It saves a 1280 × 736 video at 24 fps.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The loader downloads the checkpoint and guidance settings from the [same revision as A100](../../../models/motif_video_2b/config.json).

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/motif_video_2b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/motif_video_2b/swimming.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates one clip per prompt with seeds 42 through 56. The CPU judges score all 16 dimensions across the 15 clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model motif_video_2b
```
