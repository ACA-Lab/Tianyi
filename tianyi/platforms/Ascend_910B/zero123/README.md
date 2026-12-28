# Zero-1-to-3 on Ascend 910B

Generate a view 90° from the input. The runner downloads [Zero123](https://huggingface.co/cvlab/zero123-weights) and [CLIP ViT-L/14](https://github.com/openai/CLIP).

```bash
bash tianyi/platforms/Ascend_910B/zero123/run.sh \
  --image /workspace/tianyi/models/zero123/mug.png --azimuth 90 --output /outputs/zero123.png
```

Measure PSNR and global SSIM on four views of each of the ten [GSO objects](../../../../evaluation/gso_zero123/).

```bash
python3 -m evaluation.gso_zero123.evaluate_ascend910b
```
