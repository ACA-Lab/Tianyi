# MAXIM SIDD on Ascend 910B

The first run converts the [Google SavedModel](https://huggingface.co/google/maxim-s3-denoising-sidd) and caches the 256 × 256 graph under `HF_HOME`.

```bash
bash tianyi/platforms/Ascend_910B/maxim_s3_sidd/run.sh --image /workspace/tianyi/models/maxim_s3_sidd/bench-noisy.png --output /outputs/restored.png
```

Evaluate 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) images. Only the Judge reads the editing instructions.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model maxim_s3_sidd
```
