# V-Express on AVSpeech

Run from the repository root:

```bash
python -m evaluation.v_express_avspeech.evaluate
```

The evaluation downloads the frozen 1.2-second clips from their original YouTube sources and checks them against the recorded inputs. The 15 clip IDs and time ranges come from the [AVSpeech test annotations](https://looking-to-listen.github.io/avspeech/download.html). The reference frame, 16 kHz mono speech and V-Kps come from each clip. Seeds run from 42 through 56 in fixture order.

YouTube may require sign-in or change the source formats. To use exact inputs from the original A100 run, place the archived `dataset/media/processed/` directory at `outputs/v_express_avspeech/processed/` and use `--use-prepared`. The run ID is `M002087-vexpress-test15-20261201`.

The evaluator resamples the paired target crops from 30 to 20 FPS, then computes per-frame RGB SSIM and PSNR over 24 frames. It averages each video before averaging the 15 cases. The original paired reconstruction score was **0.7377890809700415 SSIM** and **16.863518960341576 dB PSNR**. This protocol measures same-source reconstruction. Training overlap is unknown.

## MUXI_C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/v_express/README.md)
and run from the repository root with one card. This command uses the same
15 clips and seeds as A100. Add `--use-prepared` to verify and reuse the
processed inputs described above.

```bash
python3 -m evaluation.v_express_avspeech.evaluate_MUXIC500 --model v_express
```

The CPU scorer compares 24 frame pairs per clip at 20 fps. It writes
per-frame scores and the averages across all 15 clips to
`outputs/v_express_avspeech/metrics.json`. The recorded C500 run scored
**0.738120 SSIM**.
