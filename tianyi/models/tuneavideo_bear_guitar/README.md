# Tune-A-Video Bear Guitar

Generate 8 frames at 512 × 512 and 8 FPS on one A100. The trained temporal UNet runs in FP16, using the checkpoint’s PNDM scheduler, 50 steps, guidance 7.5 and a CUDA generator. [Published weights](https://huggingface.co/Tune-A-Video-library/mo-di-bear-guitar/tree/57f894eeae3a18a86958bfd34f7f5038e5e53231) · [Sampling settings](config.json)

```bash
bash tianyi/models/tuneavideo_bear_guitar/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/tuneavideo_bear_guitar/swimmer.mp4
```

All 15 clips decoded in the archived run. The mean across 16 VBench dimensions was **0.677344**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model tuneavideo_bear_guitar
```
