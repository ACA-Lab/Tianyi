# Michelangelo on Ascend 910B

The first run downloads [Michelangelo](https://huggingface.co/Maikou/Michelangelo) and [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14).

```bash
tianyi/platforms/Ascend_910B/michelangelo/run.sh \
    --image /workspace/tianyi/models/michelangelo/mug.png --output /outputs/mug.ply
```

Evaluation reconstructs one [HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench) object from its front view and reports Chamfer distance after ICP alignment.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model michelangelo
```
