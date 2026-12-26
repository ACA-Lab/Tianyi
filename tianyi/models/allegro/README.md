# Allegro

Generate 88 frames at 1280 × 720 and 15 FPS with 100 steps and guidance 7.5. The transformer and T5 encoder use BF16, and the tiled VAE uses FP32. The text encoder receives cleaned prompts. The pipeline uses sequential CPU offload and a CUDA generator. [Checkpoint](https://huggingface.co/rhymes-ai/Allegro/tree/c1b9207bb5cb79e2aa08f3d139c17d26c0de55b6) · [Sampling settings](config.json)

```bash
bash tianyi/models/allegro/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/allegro/swimmer.mp4
```

With caption cleaning enabled, the 15 clips scored **0.702454** across 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model allegro
```
