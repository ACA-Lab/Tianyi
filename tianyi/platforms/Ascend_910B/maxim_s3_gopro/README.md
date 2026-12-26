# MAXIM GoPro on Ascend 910B

The first run converts the [Google SavedModel](https://huggingface.co/google/maxim-s3-deblurring-gopro) and caches the 256 × 256 graph under `HF_HOME`.

```bash
bash tianyi/platforms/Ascend_910B/maxim_s3_gopro/run.sh --image /workspace/tianyi/models/maxim_s3_gopro/bench-blurred.png --output /outputs/restored.png
```

Evaluate RGB PSNR on 100 paired 256 × 256 crops from [GoPro](https://huggingface.co/datasets/snah/GOPRO_Large).

```bash
python3 -m evaluation.gopro_deblur.evaluate_ascend910b --model maxim_s3_gopro
```
