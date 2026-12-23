# InfiniteZoom Mochi on MLU590

[InfiniteZoom](https://huggingface.co/martintomov/InfiniteZoom-Mochi/tree/322e30915794f9f8069eaf1aecec53a987516750) is a rank-16 LoRA for camera zooms in Mochi 1. The [Genmo sampler](https://github.com/pixillab/mochi-models/tree/0c86aebf386e6622deadfb47ff1996878cefc0ac) runs 64 steps with guidance 6. T5, the transformer and the decoder take turns on the card. The transformer uses BF16, while T5 and the decoder use FP32.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and [shared noise tables](../chronoedit_14b/README.md#inference). The first run fetches the [DiT and decoder](https://modelscope.cn/models/genmo/mochi-1-preview/files?Revision=b787c57b457105ed50e7637c74527c502be9f333) from ModelScope and the LoRA and T5 from Hugging Face. Both platforms read the same [configuration](../../../models/infinite_zoom_mochi/config.json).

```sh
bash tianyi/platforms/MLU_590/infinite_zoom_mochi/run.sh --prompt 'a person swimming in ocean' \
    --seed 42 --output /outputs/infinite-zoom.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model infinite_zoom_mochi
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips across 16 dimensions. Each sample has 37 generated frames at 848 × 480. The writer repeats the final frame to match MoviePy on A100. VBench [checks](config.json) all 38 frames of each 30 fps MP4 before scoring.
