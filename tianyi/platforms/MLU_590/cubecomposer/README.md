# CubeComposer 3K on MLU590

[CubeComposer](https://github.com/TencentARC/CubeComposer) generates a panoramic video and six square face videos from a perspective view and a camera trajectory. The 3K checkpoint uses Wan2.2 TI2V components, 15 diffusion steps and guidance scale 5. Each panorama has 27 frames at 3072 × 1536 and 8 fps.

## Inference

Use the [ODVista360](https://github.com/Omnidirectional-video-group/ODVista) test frames and captions in `outputs/cubecomposer/dataset/test/HR`. The evaluation command below prepares this directory on its first run. The runner downloads [CubeComposer](https://huggingface.co/TencentARC/CubeComposer) and [Wan2.2 TI2V](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) from Hugging Face.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/cubecomposer" bash tianyi/platforms/MLU_590/cubecomposer/run.sh \
    --data-root /outputs/dataset --output-dir /outputs/generated
```

## Evaluation

```sh
python3 evaluation/odvista360/evaluate_MLU590.py --model cubecomposer
```

Set `MLU_CARDS=0,1` to split the 20 videos across two cards. Both layouts use the same trajectories and seeds 42–61. Under `outputs/cubecomposer`, `reference_metrics.json` reports CLIP, LPIPS and FID for 540 frame pairs. `vbench_metrics.json` reports aesthetic quality, imaging quality and overall consistency for the 120 face videos.
