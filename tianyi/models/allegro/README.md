# Allegro

Generate 88 frames at 1280 × 720 and 15 FPS with 100 steps and guidance 7.5. The transformer and T5 encoder use BF16, and the tiled VAE uses FP32. The recorded pipeline disabled caption cleaning because Beautiful Soup was unavailable. This configuration sets the effective value explicitly and uses sequential CPU offload and a CUDA generator. [Checkpoint](https://huggingface.co/rhymes-ai/Allegro/tree/c1b9207bb5cb79e2aa08f3d139c17d26c0de55b6) · [Sampling settings](config.json)

```bash
bash tianyi/models/allegro/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/allegro/swimmer.mp4
```

All 15 archived videos decoded. The mean over 16 VBench dimensions was **0.680551**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model allegro
```
