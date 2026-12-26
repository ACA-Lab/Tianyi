# One-to-All 14B on MetaX C500

One-to-All animates a reference image with a pose sequence. The shared
A100 inference uses BF16 and sequential CPU offload. The benchmark
generates 49 frames at 24 fps with a 384-pixel short side, 20 steps
and image and pose guidance of 2.0 and 1.5.
[Author code](https://github.com/ssj9596/One-to-All-Animation/tree/b3c9d886c93c43e767b995e93968708ee2d410cb) ·
[Model weights](https://huggingface.co/MochunniaN1/One-to-All-14b/tree/fe3ec24879d90d885c0d472d44c0dba7ca04c269)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. The
control directory contains `pose.mp4`, `image_input.png`,
`pose_input.png` and `mask_input.png`.

Example input · [pose-control](../../../models/one_to_all_14b/pose-control/)

```sh
tianyi/platforms/MUXI_C500/one_to_all_14b/run.sh \
  --control-dir /workspace/tianyi/models/one_to_all_14b/pose-control --seed 42 \
  --output-dir /outputs/generated
```

The [cartoon evaluator](../../../../evaluation/one_to_all_cartoon/README.md)
uses the same 12 author-provided reference and driving-video pairs.
The subject-similarity scores were 0.97971 on C500 and 0.97916 on A100.

```sh
python3 -m evaluation.one_to_all_cartoon.evaluate_MUXIC500
```
