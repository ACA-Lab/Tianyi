# Nomos8k DAT 4× on Ascend 910B

Upscale the sample photo. The [weights](https://huggingface.co/Phips/4xNomos8kDAT) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/nomos8k_dat_x4/run.sh --image /workspace/tianyi/models/nomos8k_dat_x4/bench-128.png --output /outputs/upscaled.png
python3 -m evaluation.div2k_dat.evaluate_ascend910b --model nomos8k_dat_x4
```

The [DIV2K evaluation](../../../../evaluation/div2k_dat/) scores 100 center crops. The 910B acceptance run measured RGB PSNR.
