# StereoPilot Virtual KITTI 2 evaluation

Evaluate the generated right-camera view against 15 paired clips from Scene01 of Virtual KITTI 2. Each clip contains 81 frames. The evaluator reports the mean of the 15 clip SIoU scores using the official Mono2Stereo implementation. [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/) · [Mono2Stereo SIoU](https://github.com/song2yu/Mono2Stereo/blob/613d41329edfc20452c4085891ab8b4b0901a9b1/utils_depth/metrics.py)

## MetaX C500

Use the shared C500 image and an allocated render node. The runner downloads the dataset, generates the right-camera clips and scores them on the CPU.

```sh
python3 -m evaluation.stereopilot_vkitti2.evaluate_MUXIC500
```

Results are written to `outputs/stereopilot/metrics.json`. Pass `--score-only` to score existing predictions in the prepared output directory.
