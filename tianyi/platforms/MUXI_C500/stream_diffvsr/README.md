# Stream-DiffVSR on MetaX C500

Stream-DiffVSR restores video frames at 4× resolution and uses RAFT optical flow between frames. C500 shares A100's checkpoint, four denoising steps, zero guidance and seed order. [Model weights](https://huggingface.co/Jamichsu/Stream-DiffVSR/tree/1a13be9b9c908e0f33cbf61c7043bbe8bc091cad) · [Author source](https://github.com/jamichss/Stream-DiffVSR/tree/9d148ee97dfad0c26c4e5fa3368ab39b4feb9bc2)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the Stream-DiffVSR and RAFT weights.

Example input · [clips](../../../models/stream_diffvsr/clips/)

```sh
bash tianyi/platforms/MUXI_C500/stream_diffvsr/run.sh \
  --input /workspace/tianyi/models/stream_diffvsr/clips --output /outputs/restored
```

## Evaluation

```sh
python3 evaluation/spmcs_stream_diffvsr/evaluate_MUXIC500.py --model stream_diffvsr
```

The evaluation restores three SPMCS test clips and scores 93 Y-channel frame pairs. The archived all-frame PSNR and SSIM were **22.38467 dB / 0.582331** on C500 and **22.38065 dB / 0.582124** on A100. [Evaluation](../../../../evaluation/spmcs_stream_diffvsr)
