# Zero-1-to-3 on MetaX C500

Zero-1-to-3 predicts how an object looks from another camera position.
The [A100 sampler](../../../models/zero123/infer.py) uses 50 DDIM steps,
guidance 3 and eta 1 to produce a 256 × 256 view. The launcher downloads
[105000.ckpt](https://huggingface.co/cvlab/zero123-weights) and
[OpenAI CLIP ViT-L/14](https://github.com/openai/CLIP).

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. This example
moves the camera 90 degrees in azimuth and keeps its elevation and
distance unchanged.

Example input · [mug.png](../../../models/zero123/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/zero123/run.sh \
  --image /workspace/tianyi/models/zero123/mug.png \
  --azimuth 90 --output /outputs/zero123.png
```

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_zero123/README.md) uses
four calibrated views for each of ten objects. It reports mean PSNR
and global SSIM in `outputs/gso_zero123/metrics.json`.

```sh
python3 -m evaluation.gso_zero123.evaluate_MUXIC500
```
