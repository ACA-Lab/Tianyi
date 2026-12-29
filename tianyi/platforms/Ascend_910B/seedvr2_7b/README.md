# SeedVR2 7B on Ascend 910B

[SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) upscales a sequence of PNGs by 4×. Choose `standard` or `sharp` with `--variant`.

```sh
tianyi/platforms/Ascend_910B/seedvr2_7b/run.sh \
  --frames /workspace/tianyi/models/seedvr2_7b/road-frames --output-dir /outputs/restored --variant standard
tianyi/platforms/Ascend_910B/seedvr2_7b/run.sh --evaluate
```

On the 100 frames of [REDS validation sequence 027](../../../../evaluation/reds_seedvr/), mean RGB PSNR was **20.5266 dB** for standard (A100 **20.4678 dB**) and **20.4830 dB** for sharp.
