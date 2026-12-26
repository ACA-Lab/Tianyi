# Stream-DiffVSR on MLU590

Stream-DiffVSR upscales a video by 4× using four denoising steps per frame.
It uses RAFT flow to align information from earlier frames. The launcher downloads
the [Stream-DiffVSR checkpoint][weights] and torchvision RAFT weights on first use.

Example input · [clips](../../../models/stream_diffvsr/clips/)

```bash
bash tianyi/platforms/MLU_590/stream_diffvsr/run.sh \
  --input /workspace/tianyi/models/stream_diffvsr/clips
```

The evaluation downloads three [SPMCS][spmcs] clips and reports Y-channel PSNR
and SSIM over all 93 frames and over the middle frame of each clip.

```bash
python3 evaluation/spmcs_stream_diffvsr/evaluate_MLU590.py --model stream_diffvsr
```

[weights]: https://huggingface.co/Jamichsu/Stream-DiffVSR/tree/1a13be9b9c908e0f33cbf61c7043bbe8bc091cad
[spmcs]: https://github.com/jiangsutx/SPMC_VideoSR
