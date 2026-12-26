# Stable Zero123 on MetaX C500

Stable Zero123 renders an object from a new camera position given one image.
The [A100 sampler](../../../models/stable_zero123/infer.py) runs 50 DDIM
steps in FP32 with guidance 3 and eta 0. It downloads
[Stable Zero123](https://huggingface.co/stabilityai/stable-zero123) and
[OpenAI CLIP ViT-L/14](https://github.com/openai/CLIP). The checkpoint
uses the Stability AI Non-Commercial Research Community License.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. This example
changes the azimuth by 90 degrees and writes a 256 × 256 image.

Example input · [mug.png](../../../models/stable_zero123/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/stable_zero123/run.sh \
  --image /workspace/tianyi/models/stable_zero123/mug.png \
  --azimuth 90 --output /outputs/stable_zero123.png
```

## Evaluation

The [GSO evaluator](../../../../evaluation/gso_zero123/README.md) downloads
the IBRNet renderings and scores four calibrated views for each of ten
objects. See `outputs/gso_stable_zero123/metrics.json` for per-view
and mean PSNR and global SSIM.

```sh
python3 -m evaluation.gso_zero123.evaluate_MUXIC500 --model stable_zero123
```
