# Vista on Ascend 910B

Predict 24 future frames from one driving image with [Vista](https://huggingface.co/OpenDriveLab/Vista) and its [OpenCLIP encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K).

```bash
bash tianyi/platforms/Ascend_910B/vista/run.sh --image /workspace/tianyi/models/vista/road.jpg --seed 42 --output-dir /outputs/vista
```

The [Virtual KITTI 2 evaluation](../../../../evaluation/vkitti2_future/) measures PSNR and SSIM on 15 driving sequences. Add `--score-only` to reuse the generated frames.

```bash
python3 -m evaluation.vkitti2_future.evaluate_ascend910b
```
