# Zero-1-to-3 on MLU590

Zero-1-to-3 renders a view of an object from one reference image and a camera offset. Both platforms use the released 105,000-step checkpoint, CLIP ViT-L/14 and the native DDIM sampler. The FP32 benchmark uses 50 steps, guidance 3 and eta 1. [Checkpoint](https://huggingface.co/cvlab/zero123-weights/tree/0d0449b53872071381da17c3335156202c1f2d62)

Example input · [mug.png](../../../models/zero123/mug.png)

```sh
bash tianyi/platforms/MLU_590/zero123/run.sh \
  --image /workspace/tianyi/models/zero123/mug.png \
  --azimuth 90 --output /outputs/view.png
```

The evaluator scores four views of each of ten Google Scanned Objects and reports PSNR and global SSIM. Each view uses the calibrated relative camera in [fixtures.json](../../../../evaluation/gso_zero123/fixtures.json).

```sh
python3 evaluation/gso_zero123/evaluate_MLU590.py --model zero123
```
