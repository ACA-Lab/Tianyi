# Hi3D on Ascend 910B

Generate a 16-frame orbit. The runner fetches [Hi3D](https://huggingface.co/hbyang/Hi3D) and [U2NET](https://github.com/danielgatis/rembg/releases/tag/v0.0.0). The refined video is `second.mp4` at 1024 × 1024, 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/hi3d/run.sh \
  --image /workspace/tianyi/models/hi3d/mug.png --elevation 5 --seed 42 --output-dir /outputs/hi3d
```

Measure PSNR and SSIM on the five [GSO views](../../../../evaluation/hi3d_gso/).

```bash
python3 -m evaluation.hi3d_gso.evaluate_ascend910b
```
