# SwiftVR

Restore a low-resolution video with SwiftVR's streaming 4× model. The A100 run used BF16, SDPA and 24-frame chunks with zero overlap. [SwiftVR source](https://github.com/H-oliday/SwiftVR/tree/dbec2f993ab5b0abf9a2ae2eae67117d5cadb8a7) · [Model weights](https://huggingface.co/H-oliday/SwiftVR/tree/743ed2530c550764905400f38eb6cc41af5abc80)

Example input · [compressed-road.mp4](compressed-road.mp4)

```sh
bash tianyi/models/swiftvr/run.sh --input /workspace/tianyi/models/swiftvr/compressed-road.mp4 --output /outputs/restored.mp4
```

```sh
python3 evaluation/reds_swiftvr/evaluate.py
```

The evaluation uses all 30 sequences of the official 2019 REDS validation split with ×4 bicubic inputs. It runs on one A100, as in the archived evaluation. SwiftVR emits 97 of the 100 frames per sequence and crops the frame height, so the scorer pairs the emitted PNGs with the corresponding top-left 1280 × 704 regions of the reference frames. Averaging by sequence gives **22.22381 dB RGB PSNR** and **0.58190441 RGB SSIM** across 2,910 frames. [REDS dataset and CC BY 4.0 attribution](https://seungjunnah.github.io/Datasets/reds.html)
