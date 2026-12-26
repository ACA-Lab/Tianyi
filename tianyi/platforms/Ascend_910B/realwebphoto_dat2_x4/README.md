# RealWebPhoto v4 DAT2 4× on Ascend 910B

The NPU graph takes a 64 × 64 RGB image. The [weights](https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/realwebphoto_dat2_x4/run.sh --image /workspace/tianyi/models/apisr_grl_gan_x4_onnx/bench-64.png --output /outputs/upscaled.png
python3 -m evaluation.div2k_dat.evaluate_ascend910b --model realwebphoto_dat2_x4
```

The [DIV2K evaluation](../../../../evaluation/div2k_dat/) scores 100 center crops. The 910B acceptance run measured RGB PSNR.
