# Intel LDM3D-4C on Ascend 910B

[LDM3D-4C](https://huggingface.co/Intel/ldm3d-4c) writes a 512 × 512 RGB image
and a 16-bit depth map after 50 DDIM steps.

```sh
tianyi/platforms/Ascend_910B/ldm3d_4c/run.sh \
  --prompt 'Two giraffes in a room with people looking at them.' --seed 42 --output-dir /outputs/giraffes
tianyi/platforms/Ascend_910B/ldm3d_4c/run.sh --evaluate
```

Evaluation downloads [COCO 2014 captions](https://cocodataset.org/#download)
and scores 100 RGB images with [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14).
Mean cosine similarity was 0.25701 on 910B and 0.25748 on A100.
