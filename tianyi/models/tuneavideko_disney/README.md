# Tune-A-VideKO Disney

Generate 14 frames at 512 × 512 and 8 FPS on one A100. The trained temporal UNet runs in FP16, using the checkpoint’s PNDM scheduler, 50 steps, guidance 7.5 and a CUDA generator. [Published weights](https://huggingface.co/kyujinpy/Tune-A-VideKO-disney/tree/74f1980cbebb508571ff8cc878897c7341b59474) · [Sampling settings](config.json)

```bash
bash tianyi/models/tuneavideko_disney/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/tuneavideko_disney/swimmer.mp4
```

All 15 clips decoded in the archived run. The mean across 16 VBench dimensions was **0.540191**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model tuneavideko_disney
```
