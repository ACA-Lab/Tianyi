# Hotshot-XL on MLU590

Hotshot-XL animates a text prompt into an eight-frame clip. The
[shared A100 settings](../../../models/hotshot_xl/config.json) use
672 × 384 pixels, 8 fps and 30 Euler ancestral steps with guidance 7.5.

## Inference

Run from the repository root. The first run downloads
[Hotshot-XL](https://huggingface.co/hotshotco/Hotshot-XL/tree/300d6a691ab6d62e74348f2e0d430e6d82ee2864).

```bash
bash tianyi/platforms/MLU_590/hotshot_xl/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/hotshot_xl/swimmer.mp4
```

Both platforms draw the initial noise and each step’s noise on CPU.
The MLU runs both text encoders, the UNet and the VAE. Its FP16 path
rounds the Euler coefficients before multiplication and the per-frame
convolution results before adding the bias.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hotshot_xl
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips
on CPU. The mean across 16 dimensions was **0.585159** on MLU590 and
**0.615780** on A100.
