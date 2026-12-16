# CubeComposer 3K on MetaX C500

[CubeComposer](https://github.com/TencentARC/CubeComposer) turns perspective video into a 3072 × 1536 panorama and six cubemap face videos. The C500 launcher uses the [A100 inference code](../../../models/cubecomposer/infer.py) with 15 diffusion steps, guidance 5 and the same camera trajectories.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. Place the [ODVista360](https://github.com/Omnidirectional-video-group/ODVista) test frames and captions under `outputs/cubecomposer_c500/dataset/test/HR`. The first run downloads [CubeComposer 3K](https://huggingface.co/TencentARC/CubeComposer) and [Wan2.2 TI2V](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) from Hugging Face.

~~~sh
TIANYI_OUTPUT_DIR="$PWD/outputs/cubecomposer_c500" bash tianyi/platforms/MUXI_C500/cubecomposer/run.sh \
  --data-root /outputs/dataset --output-dir /outputs/generated
~~~

## Evaluation

The [ODVista360 evaluator](../../../../evaluation/odvista360/README.md) downloads the test split and captions, generates 20 panoramas with seeds 42 through 61, then scores the panoramas and cube faces.

~~~sh
python3 -m evaluation.odvista360.evaluate_MUXIC500
~~~
