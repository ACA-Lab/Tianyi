# TRELLIS Image Large on MLU590

[TRELLIS Image Large](https://github.com/microsoft/TRELLIS) reconstructs a
3D mesh from one image. Put an RGBA image with a foreground alpha mask at
`outputs/source.png`. The runner downloads the pinned [TRELLIS checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large/tree/25e0d31ffbebe4b5a97464dd851910efc3002d96)
and Meta's DINOv2 encoder weights.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/trellis_image_large/run.sh \
  --image /outputs/source.png --output /outputs/mesh.ply
```

```bash
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model trellis_image_large
```

The evaluation downloads view 000 and the reference mesh for the same
HY3D-Bench test object used on A100. It runs both sampling stages for 8 steps
with seed 42 and writes the mesh and Chamfer-L1 score to
`outputs/trellis_image_large/hy3d-test-object-mlu590`.
