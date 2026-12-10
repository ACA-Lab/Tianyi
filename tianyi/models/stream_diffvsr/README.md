# Stream-DiffVSR

Upscale clips by 4× with four denoising steps and RAFT optical flow. The input directory contains one folder of numbered PNGs per clip. The original run and reproduction both use one A100. [Source](https://github.com/jamichss/Stream-DiffVSR/tree/9d148ee97dfad0c26c4e5fa3368ab39b4feb9bc2) · [Checkpoint](https://huggingface.co/Jamichsu/Stream-DiffVSR/tree/1a13be9b9c908e0f33cbf61c7043bbe8bc091cad)

Example input · [clips](clips/)

```sh
bash tianyi/models/stream_diffvsr/run.sh --input /workspace/tianyi/models/stream_diffvsr/clips --output /outputs/restored
```

```sh
python3 evaluation/spmcs_stream_diffvsr/evaluate.py
```

The evaluation uses 93 paired frames from three complete SPMCS test clips selected with seed 42. It scores Y-channel PSNR and SSIM after Lanczos-resizing the reference to match the restored frame geometry. The archived all-frame result was **22.38065 dB / 0.582124**, and the central-frame result was **22.35050 dB / 0.579370**. [SPMCS dataset](https://github.com/jiangsutx/SPMC_VideoSR)
