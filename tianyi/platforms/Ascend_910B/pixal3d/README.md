# Pixal3D on Ascend 910B

Use a foreground image with a transparent or plain background. The runner fetches [Pixal3D](https://huggingface.co/TencentARC/Pixal3D), [DINOv3](https://modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m) and [NAF](https://github.com/valeoai/NAF/releases/tag/model).

```bash
bash tianyi/platforms/Ascend_910B/pixal3d/run.sh \
    --image /workspace/tianyi/models/pixal3d/mug.png --output /outputs/mug.glb
```

Measure Chamfer-L1 on the first [registered GSO view](../../../../evaluation/gso_pixal3d/). The evaluator downloads the image and reference mesh.

```bash
python3 -m evaluation.gso_pixal3d.evaluate_ascend910b --model pixal3d
```
