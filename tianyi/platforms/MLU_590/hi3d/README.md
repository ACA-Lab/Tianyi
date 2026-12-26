# Hi3D on MLU590

[Hi3D](https://github.com/yanghb22-fdu/Hi3D-Official) generates a 16-frame
orbit from one object image. U2NET removes the background on CPU. The first
stage generates a 512 × 512 orbit on the MLU, and the second refines those
frames at 1024 × 1024. Each stage uses 25 Euler EDM steps.

## Inference

Set `--elevation` to the camera
elevation in degrees. The first run downloads the two stages and their
encoders from [Hugging Face](https://huggingface.co/hbyang/Hi3D) and
[U2NET](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) from rembg.

Example input · [mug.png](../../../models/hi3d/mug.png)

```bash
bash tianyi/platforms/MLU_590/hi3d/run.sh \
  --image /workspace/tianyi/models/hi3d/mug.png \
  --elevation 5 --seed 42 --output-dir /outputs/hi3d
```

The two stages save `first.mp4` and `second.mp4` at 8 fps.

## Evaluation

```bash
python3 evaluation/hi3d_gso/evaluate_MLU590.py --model hi3d
```

The [GSO evaluation](../../../../evaluation/hi3d_gso/README.md) downloads
the render archive and compares one frame per object with the nearest
available camera view. It reports full-frame PSNR and SSIM for five objects
in `outputs/hi3d/hi3d-gso-mlu590/metrics.json`.
