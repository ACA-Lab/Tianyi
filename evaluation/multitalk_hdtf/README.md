# MultiTalk on HDTF

Run the fixed paired reconstruction evaluation from the repository root:

```bash
python -m evaluation.multitalk_hdtf.evaluate
```

The evaluation downloads the pinned [HDTF](https://huggingface.co/datasets/global-optima-research/HDTF) test clip `RD_Radio10_000_1944_2024.mp4` and extracts its first frame and 16 kHz mono speech. It uses the HDTF caption verbatim and seed 42. The 40-step inference run outputs a 49-frame video. SyncNet scores the audio and video streams muxed in that output.

The archived one-clip result is Sync-D **8.206215** and Sync-C **6.392503**. This single-pair synchrony measurement uses a reference frame and speech from the same clip. Training overlap is unknown.

Video and metrics are written to `outputs/multitalk_hdtf/`.
