# Tune-A-Video Redshift Man Skiing

Generate 8 frames at 512 × 512 and 8 FPS on one A100. The trained temporal UNet runs in FP16, using the checkpoint’s PNDM scheduler, 50 steps, guidance 7.5 and a CUDA generator. [Published weights](https://huggingface.co/Tune-A-Video-library/redshift-man-skiing/tree/9cf1a15e2b2edd8f0113fbc957f4c4808a9c05c5) · [Sampling settings](config.json)

```bash
bash tianyi/models/tuneavideo_redshift_man_skiing/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/tuneavideo_redshift_man_skiing/swimmer.mp4
```

All 15 clips decoded in the archived run. The mean across 16 VBench dimensions was **0.710501**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model tuneavideo_redshift_man_skiing
```
