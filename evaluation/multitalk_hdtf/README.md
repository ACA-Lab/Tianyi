# MultiTalk on HDTF

Run the fixed paired reconstruction evaluation from the repository root:

```bash
python -m evaluation.multitalk_hdtf.evaluate
```

The evaluation downloads the pinned [HDTF](https://huggingface.co/datasets/global-optima-research/HDTF) test clip `RD_Radio10_000_1944_2024.mp4` and extracts its first frame and 16 kHz mono speech. It uses the HDTF caption verbatim and seed 42. The 40-step inference run outputs a 49-frame video. SyncNet scores the audio and video streams muxed in that output.

The archived one-clip result is Sync-D **8.206215** and Sync-C **6.392503**. This single-pair synchrony measurement uses a reference frame and speech from the same clip. Training overlap is unknown.

Video and metrics are written to `outputs/multitalk_hdtf/`.

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/meigen_multitalk/README.md#inference), then run the same HDTF pair with the A100 caption, seed and 40 sampling steps.

```sh
python3 -m evaluation.multitalk_hdtf.evaluate_MUXIC500 --model meigen_multitalk
```

The evaluator writes `multitalk.mp4` and `multitalk.metrics.json` to `outputs/multitalk_hdtf_muxic500/`. Add `--score-only` to run SyncNet on an existing clip. Lower Sync-D means closer agreement between lip motion and speech.

Using FFmpeg 4.2 for the final audio and video mux and the same CPU SyncNet scorer, the archived A100 clip scored **8.210484** and the remuxed C500 clip scored **8.512937**. Both had zero frames of offset.
