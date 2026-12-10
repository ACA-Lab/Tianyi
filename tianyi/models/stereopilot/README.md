# StereoPilot

Generate the right-eye view from a left-camera video. The runner downloads the [StereoPilot checkpoint](https://huggingface.co/KlingTeam/StereoPilot) and pinned Wan 2.1 components. The archived A100 run used 81 frames at 832 × 480, 16 FPS, 30 UniPC steps and the parallel-stereo domain.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [road-motion.mp4](road-motion.mp4)

```bash
tianyi/models/stereopilot/run.sh --requests /workspace/tianyi/models/stereopilot/sample-request.jsonl
```

```bash
scripts/run_a100.sh a100-cu124-vista-score python -m evaluation.stereopilot_vkitti2.evaluate --prepare-only
scripts/run_a100.sh a100-cu124-vista-score python -m evaluation.stereopilot_vkitti2.evaluate
```

The evaluation uses 15 paired clips from three variations of Scene01 in [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/) (CC BY-NC-SA 3.0). The archived macro-average **SIoU was 0.2184226546**. The evaluator uses the pinned [Mono2Stereo implementation](https://github.com/song2yu/Mono2Stereo/blob/613d41329edfc20452c4085891ab8b4b0901a9b1/utils_depth/metrics.py) and reports PSNR, SSIM, RMSE and the unchanged left-camera baseline.
