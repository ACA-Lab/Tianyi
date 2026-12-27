# NAVA on Ascend 910B

The runner downloads [NAVA FP8](https://huggingface.co/baidu/NAVA) and writes a 145-frame, 1280 × 704 video with stereo audio.

```bash
bash tianyi/platforms/Ascend_910B/nava/run.sh --prompt 'Waves break on a rocky shore' --seed 42 --output /outputs/waves.mp4
```

[VBench](../../../../evaluation/vbench_t2v/) scores the video tracks of 15 clips across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model nava
```
