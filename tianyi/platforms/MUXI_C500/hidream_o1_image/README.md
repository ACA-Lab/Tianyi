# HiDream O1 Image on MetaX C500

HiDream O1 edits one reference image from a text instruction. The first run
downloads the full BF16 [ModelScope checkpoint](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image)
using the [pinned file list](../../../models/hidream_o1_image/config.json).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [castle.jpg](../../../models/hidream_o1_image/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/hidream_o1_image/run.sh \
  --image /workspace/tianyi/models/hidream_o1_image/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The [native sampler](https://github.com/HiDream-ai/HiDream-O1-Image/blob/3237a638a5c2c7be106b0175958f4c0db8c2dfbf/models/pipeline.py)
uses 50 FlowUniPC steps with shift 3 and guidance 5. It selects 2048 × 2048
for the requested square canvas. The [shared inference entry point](../../../models/hidream_o1_image/infer.py)
resizes the result to 512 × 512 with Lanczos on both A100 and C500 before scoring.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 original photos
and editing instructions with seeds 42–91. The sampler adds one to each seed
when drawing CPU noise. The normalized judge mean was **0.770** on C500
and **0.778** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model hidream_o1_image
```
