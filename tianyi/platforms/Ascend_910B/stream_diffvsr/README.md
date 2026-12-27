# Stream-DiffVSR on Ascend 910B

The runner downloads [Stream-DiffVSR](https://huggingface.co/Jamichsu/Stream-DiffVSR) and [RAFT Large](https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth). Put each clip in a separate folder of numbered PNGs, as in [clips](../../../models/stream_diffvsr/clips/).

```bash
bash tianyi/platforms/Ascend_910B/stream_diffvsr/run.sh --input /workspace/tianyi/models/stream_diffvsr/clips --output /outputs/restored
```

The evaluation fetches three [SPMCS clips](https://github.com/jiangsutx/SPMC_VideoSR) and reports Y-channel PSNR and SSIM over all 93 frames and the three center frames.

```bash
python3 -m evaluation.spmcs_stream_diffvsr.evaluate_ascend910b --model stream_diffvsr
```
