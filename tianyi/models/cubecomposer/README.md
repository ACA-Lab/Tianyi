# CubeComposer 3K

Generate 3072 × 1536 panoramas and six cubemap face videos with the published 3K checkpoint. The A100 launcher uses the pinned Wan2.2 TI2V components, 15 diffusion steps and guidance scale 5. The input directory follows the ODVista360 `test/HR` layout with frames and captions. [CubeComposer](https://github.com/TencentARC/CubeComposer) · [Model weights](https://huggingface.co/TencentARC/CubeComposer)

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/cubecomposer" bash tianyi/models/cubecomposer/run.sh \
    --data-root /outputs/dataset --output-dir /outputs/generated
```

[ODVista360 evaluation](../../../evaluation/odvista360/README.md)
