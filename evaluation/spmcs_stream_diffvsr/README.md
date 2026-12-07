# Stream-DiffVSR on SPMCS

The evaluator downloads the 93 frozen pairs from three SPMCS test clips. It keeps each clip in frame order and uses seeds 42, 43 and 44. The reference frames are resized with Lanczos to the restored 960 × 528 geometry. The evaluator records BT.601 Y-channel PSNR and SSIM over all frames and separately for the central frame of each clip. [SPMCS dataset](https://github.com/jiangsutx/SPMC_VideoSR)

```sh
python3 evaluation/spmcs_stream_diffvsr/evaluate.py
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/spmcs_stream_diffvsr/evaluate_MUXIC500.py --model stream_diffvsr
```
