# Allegro T2V 40×720p

Generate 40 frames at 1280 × 720 and 15 FPS with 100 steps and guidance 7.5. The transformer and T5 encoder use BF16, and the tiled VAE uses FP32. The recorded pipeline used Beautiful Soup caption cleaning, model CPU offload and a CPU generator. [Checkpoint](https://huggingface.co/rhymes-ai/Allegro-T2V-40x720P/tree/f59ab0f7ca06f45f7f8075e430f71e310b11b1fe) · [Sampling settings](config.json)

```bash
bash tianyi/models/allegro_t2v_40x720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/allegro_t2v_40x720p/swimmer.mp4
```

All 15 archived videos decoded. The mean over 16 VBench dimensions was **0.703152**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model allegro_t2v_40x720p
```
